"""Verify the frozen split and exercise only the training and validation loaders."""
import csv
import hashlib
import json
from pathlib import Path

from archive_dataset_v1 import ARCHIVE, HOME, PROJECT, check, sha

SPLITS = {
    'train': '03_train',
    'validation': '04_validation',
    'candidate': '05_test_candidates/synthetic',
}
EXPECTED = dict(train=60, validation=10, candidate=20)
LOCK = PROJECT / 'configs' / 'dataset_v1.json'
MANIFESTS = '07_manifests'


def records(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def source_digest(original):
    items = sorted((r['path'], r['sha256']) for r in original)
    return hashlib.sha256(json.dumps(items, separators=(',', ':')).encode()).hexdigest()


def verify(root=HOME, lock=None):
    if lock is None:
        lock = json.loads(LOCK.read_text(encoding='utf-8-sig'))
    check(lock['version'] == 1 and lock['test_status'] == 'candidate_only', 'Invalid protocol')
    check(sha(ARCHIVE) == ARCHIVE.with_suffix('.sha256').read_text().split()[0], 'Archive mismatch')
    original = records(ARCHIVE.parent / 'original_sha256.csv')
    check(len(original) == 738 and source_digest(original) == lock['source_tree_sha256'], 'Source manifest mismatch')
    originals = {r['path']: r['sha256'] for r in original}
    folder = root / MANIFESTS
    scenes = records(folder / 'scenes.csv')
    check(len(scenes) == 90, 'Scene list mismatch')
    grouped = {r['scene']: r['split'] for r in scenes}
    check(len(grouped) == 90, 'Repeated scene')
    check({r['scene'] for r in scenes if r['train_only'] == '1'} ==
          {f'H{i:03d}' for i in range(21, 101, 2)}, 'Historical assignment changed')
    for r in scenes:
        i = int(r['scene'][1:])
        check((int(r['pair1']), int(r['pair2'])) == (i, i + 1), r['scene'])
    all_pairs, all_hashes = set(), set()
    result = {}
    for split, path in SPLITS.items():
        ids = lock['scenes'][split]
        check(len(set(ids)) == len(ids) == EXPECTED[split], split)
        check(sorted(ids) == sorted(k for k, v in grouped.items() if v == split), split)
        data = records(folder / (split + '.csv'))
        check(len(data) == len(ids) * 2, split)
        folders = set()
        actual = set()
        for r in data:
            i = int(r['pair'])
            scene = f'H{(i - 1) // 2 * 2 + 1:03d}'
            check(i not in all_pairs and 21 <= i <= 200, f'Invalid pair {i}')
            check(scene == r['scene'] and scene in ids and r['split'] == split, r)
            check(i > 100 or split == 'train', 'Historical exposure')
            all_pairs.add(i)
            d = root / path / f'pair{i}'
            folders.add(d)
            files = [d / 'A.jpg', d / 'B.jpg']
            check(set(d.iterdir()) == set(files), d)
            for side, p in zip('AB', files):
                src = f'dataset/History/pair{i}/{side}.jpg'
                check(p.is_file() and not p.is_symlink() and p.relative_to(root).as_posix() == r[side], p)
                digest = sha(p)
                check(digest == r['sha_' + side] == originals[src] and r['source_' + side] == src, p)
                check(digest not in all_hashes, 'Duplicate image ' + str(p))
                all_hashes.add(digest)
            actual.add(tuple(files))
        check(set((root / path).iterdir()) == folders, path)
        result[split] = actual
    check(all_pairs == set(range(21, 201)) and len(all_hashes) == 360, 'Incomplete History inventory')
    for name, digest in lock['manifest_sha256'].items():
        check(sha(folder / name) == digest, name)
    print('Verified 90 disjoint scene IDs, 180 pairs, 360 unique source hashes. Candidates quarantined.')
    return result


def check_loaders():
    expected = verify()
    import sys
    sys.path.insert(0, str(PROJECT))
    import torch
    from src.data.multifocus_dataset import MultiFocusDataset

    torch.set_num_threads(2)
    for name in ('train', 'validation'):
        ds = MultiFocusDataset(str(HOME / SPLITS[name]), img_size=256, training=False)
        paths = {(Path(a), Path(b)) for a, b in ds.image_pairs}
        check(len(ds) == len(paths) and paths == expected[name], 'Loader mismatch ' + name)
        for i in range(len(ds)):
            for x in ds[i]:
                check(tuple(x.shape) == (3, 256, 256) and torch.isfinite(x).all().item()
                      and 0 <= x.min().item() <= x.max().item() <= 1, (name, i))
        print(name, len(ds), 'pairs OK at 256 px, CPU only')
    print('No training or evaluation performed.')


if __name__ == '__main__':
    check_loaders()
