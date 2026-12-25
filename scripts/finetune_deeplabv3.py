import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights


class SegmentationDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None, mask_transform=None, img_size=512, ignore_index=255):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.img_size = img_size
        self.ignore_index = ignore_index
        self.transform = transform
        self.mask_transform = mask_transform

        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")
        if not self.mask_dir.exists():
            raise FileNotFoundError(f"Mask directory not found: {self.mask_dir}")

        image_files = sorted([p for p in self.image_dir.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}])
        self.samples = []
        for img_path in image_files:
            mask_path = self.mask_dir / img_path.name
            if not mask_path.exists():
                mask_path = self.mask_dir / (img_path.stem + '.png')
            if mask_path.exists():
                self.samples.append((img_path, mask_path))
        if len(self.samples) == 0:
            raise ValueError(f"No matching image-mask pairs found in {image_dir} and {mask_dir}")

        if self.transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
            ])
        if self.mask_transform is None:
            self.mask_transform = transforms.Compose([
                transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.NEAREST),
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_path, mask_path = self.samples[idx]
        image = Image.open(image_path).convert('RGB')
        mask = Image.open(mask_path)

        image = self.transform(image)
        mask = self.mask_transform(mask)
        mask = torch.from_numpy(np.array(mask, dtype='int64'))

        return image, mask


def parse_args():
    parser = argparse.ArgumentParser(description='Fine-tune DeepLabV3 on your own segmentation dataset.')

    parser.add_argument('--train-images', type=str, required=True, help='Path to train images folder')
    parser.add_argument('--train-masks', type=str, required=True, help='Path to train masks folder')
    parser.add_argument('--val-images', type=str, required=True, help='Path to val images folder')
    parser.add_argument('--val-masks', type=str, required=True, help='Path to val masks folder')

    parser.add_argument('--img-size', type=int, default=512, help='Resize short edge / crop size for training')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--num-classes', type=int, default=2, help='Number of segmentation classes')
    parser.add_argument('--device', type=str, default=None, help='cuda or cpu')
    parser.add_argument('--output-dir', type=str, default='deeplab_finetune_runs')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume')
    parser.add_argument('--freeze-backbone-epochs', type=int, default=2, help='Epochs to freeze backbone before full fine-tune')
    parser.add_argument('--no-pretrained', action='store_true', help='Do not use official pretrained DeepLabv3 weights')
    parser.add_argument('--save-every', type=int, default=5, help='Save checkpoint every N epochs')
    return parser.parse_args()


def build_model(num_classes, use_pretrained=True):
    if use_pretrained:
        weights = DeepLabV3_ResNet50_Weights.DEFAULT
        model = deeplabv3_resnet50(weights=weights)
    else:
        model = deeplabv3_resnet50(weights=None)

    # replace the classifier head for the target class count
    model.classifier[-1] = nn.Conv2d(256, num_classes, kernel_size=1)
    model.aux_classifier[-1] = nn.Conv2d(256, num_classes, kernel_size=1)
    return model


def collate_fn(batch):
    images, masks = zip(*batch)
    images = torch.stack(images, dim=0)
    masks = torch.stack(masks, dim=0)
    return images, masks


def compute_mean_iou(pred, target, num_classes, ignore_index=255):
    ious = []
    pred = pred.detach().cpu().numpy()
    target = target.detach().cpu().numpy()
    for cls in range(num_classes):
        if cls == ignore_index:
            continue
        pred_mask = (pred == cls)
        target_mask = (target == cls)
        intersection = (pred_mask & target_mask).sum()
        union = (pred_mask | target_mask).sum()
        if union == 0:
            continue
        ious.append(intersection / union)
    if len(ious) == 0:
        return 0.0
    return float(sum(ious) / len(ious))


def evaluate(model, loader, device, num_classes, ignore_index=255):
    model.eval()
    total_loss = 0.0
    total_iou = 0.0
    count = 0
    criterion = nn.CrossEntropyLoss(ignore_index=ignore_index)

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)
            outputs = model(images)['out']
            loss = criterion(outputs, masks)
            total_loss += loss.item() * images.size(0)

            preds = outputs.argmax(dim=1)
            total_iou += compute_mean_iou(preds, masks, num_classes, ignore_index)
            count += 1

    return total_loss / max(count, 1), total_iou / max(count, 1)


def train_one_epoch(model, loader, optimizer, device, num_classes, epoch, total_epochs, freeze_backbone):
    model.train()
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    running_loss = 0.0
    for step, (images, masks) in enumerate(loader, start=1):
        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)['out']
        loss = criterion(outputs, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        if step % 20 == 0:
            print(f"Epoch [{epoch}/{total_epochs}] Step [{step}/{len(loader)}] Loss: {running_loss / step:.4f}")

    print(f"Epoch [{epoch}/{total_epochs}] train loss: {running_loss / len(loader):.4f}")
    return running_loss / len(loader)


def save_checkpoint(model, optimizer, epoch, output_dir, name='checkpoint.pth'):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / name
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, path)
    print(f"Saved checkpoint: {path}")


def main():
    import numpy as np

    args = parse_args()
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Using device: {device}")

    # build transforms using DeepLabv3 normalization metadata
    weights = DeepLabV3_ResNet50_Weights.DEFAULT
    mean = weights.meta['mean']
    std = weights.meta['std']
    normalize = transforms.Normalize(mean=mean, std=std)
    transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        normalize,
    ])
    mask_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size), interpolation=transforms.InterpolationMode.NEAREST),
    ])

    train_dataset = SegmentationDataset(
        args.train_images,
        args.train_masks,
        transform=transform,
        mask_transform=mask_transform,
        img_size=args.img_size,
    )
    val_dataset = SegmentationDataset(
        args.val_images,
        args.val_masks,
        transform=transform,
        mask_transform=mask_transform,
        img_size=args.img_size,
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=collate_fn)

    model = build_model(args.num_classes, use_pretrained=not args.no_pretrained)
    model = model.to(device)

    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Resumed model from {args.resume}")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    if args.freeze_backbone_epochs > 0:
        for name, param in model.backbone.named_parameters():
            param.requires_grad = False
        print(f"Freezing backbone for first {args.freeze_backbone_epochs} epochs")

    best_iou = 0.0
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        if epoch == args.freeze_backbone_epochs + 1:
            for name, param in model.backbone.named_parameters():
                param.requires_grad = True
            print("Unfreezing backbone and continuing full fine-tuning")

        train_loss = train_one_epoch(model, train_loader, optimizer, device, args.num_classes, epoch, args.epochs, args.freeze_backbone_epochs)
        val_loss, val_iou = evaluate(model, val_loader, device, args.num_classes)
        print(f"Epoch [{epoch}/{args.epochs}] val loss: {val_loss:.4f} mean IoU: {val_iou:.4f}")

        if val_iou > best_iou:
            best_iou = val_iou
            save_checkpoint(model, optimizer, epoch, output_dir, name='best_deeplabv3.pth')

        if epoch % args.save_every == 0:
            save_checkpoint(model, optimizer, epoch, output_dir, name=f'checkpoint_epoch_{epoch}.pth')

    print(f"Training finished. Best val mIoU: {best_iou:.4f}")


if __name__ == '__main__':
    import numpy as np
    main()
