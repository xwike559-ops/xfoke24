"""Build an offline, train/validation-only visual index with no candidate previews."""
from html import escape
from check_dataset_v1 import HOME, MANIFESTS, records, verify

PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>多聚焦图像融合 · 数据集 v1</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f7;color:#172e39;font:15px/1.65 "Microsoft YaHei UI",sans-serif}
main,header{width:min(1170px,94%);margin:auto}header{padding:34px 0 14px}h1{font-size:clamp(26px,4vw,38px);margin:0;letter-spacing:1px}
p{margin:6px 0 12px}a{color:#006959;text-underline-offset:4px}nav,a{margin-right:14px}
nav{display:flex;flex-wrap:wrap;gap:4px}small{color:#48616a}header small{letter-spacing:2px;font:bold 13px Consolas,monospace;color:#066958}
#filters{position:sticky;top:0;z-index:2;display:flex;flex-wrap:wrap;align-items:center;gap:9px;padding:12px 0;background:#f3f5f7}
button,input{border-radius:8px;font:inherit;padding:8px 14px;background:white;border:1px solid #cad6d9;color:inherit}
button{cursor:pointer}button[aria-pressed=true]{color:white;background:#104d4b}input{width:min(100%,205px)}
#count{color:#446068}.list{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,480px),1fr));gap:18px;padding-bottom:36px}
article{border:1px solid #dbe3e7;border-radius:13px;padding:15px;background:white;max-width:660px}
.bar{display:flex;align-items:center;gap:12px;flex-wrap:wrap}b{font:700 19px Consolas,monospace}.tag{font-weight:bold;color:#006959}.validation{color:#3e51a2}.candidate{color:#94581d}
.images{display:grid;grid-template-columns:repeat(4,1fr);gap:4px;margin:12px 0 0}
.images a{margin:0;text-align:center;font:13px/1.9 Consolas,monospace;text-decoration:none}
.images a:nth-child(2){margin-right:5px}.images img{width:100%;aspect-ratio:1;display:block;border-radius:5px}
.images a:hover{outline:2px solid #007c72}.note{border-left:3px solid #b68229;padding-left:12px;color:#78521c}
</style></head>
<body><header><small>MULTIFUSION &nbsp; / &nbsp; DATASET V1</small>
<h1>一个场景，两种模糊处理</h1>
<p>共 90 个场景组 · 180 对 · 360 张图。每组的两个版本始终在同一集合。点击下方图片查看 520 × 520 原图。</p>
<p class="note">20 组测试候选只显示编号。原图来源和早期训练使用范围待核实，暂不用于选模型或报告最终成绩。</p>
<nav><a href="07_manifests/scenes.csv">场景清单</a><a href="07_manifests/train.csv">训练清单</a>
<a href="07_manifests/validation.csv">验证清单</a><a href="02_audit/related_pairs.csv">相似性审计</a>
<a href="07_manifests/protocol.json">划分协议</a><a href="00_archive/dataset_before_v1.zip">原结构存档</a></nav>
</header>
<main><div id="filters">
<button data-filter="train" aria-pressed="true">训练 · 60 组</button>
<button data-filter="validation" aria-pressed="false">验证 · 10 组</button>
<button data-filter="candidate" aria-pressed="false">封存候选 · 20 组</button>
<button data-filter="all" aria-pressed="false">全部编号</button>
<input type="search" placeholder="编号，如 22 或 H021" aria-label="搜索场景号或图像对号">
<span id="count" role="status"></span></div>
<small>组内相关系数越接近 1，全局明暗分布越相似。它用于核对场景，不能评价融合质量。</small>
<p id="zero" hidden>没有匹配的编号。可选择“全部编号”跨集合查找。</p>
<div class="list">__CARDS__</div></main>
<script>
const cards=[...document.querySelectorAll('article')],buttons=[...document.querySelectorAll('button')],input=document.querySelector('input');
let mode='train';
function select(){
 const key=input.value.trim().toUpperCase().replace(/^(PAIR|H)0*/,'').replace(/^0+/,'');
 let number=0;
 for(const c of cards){
   c.hidden=(mode!='all'&&mode!=c.dataset.split)||(key!==''&&!c.dataset.ids.split(',').includes(key));
   if(!c.hidden){number++;for(const img of c.querySelectorAll('img[data-src]')){img.src=img.dataset.src;img.removeAttribute('data-src')}}
 }
 document.getElementById('count').textContent=number+' 组 / '+(number*2)+' 对';
 document.getElementById('zero').hidden=number!==0;
 for(const b of buttons)b.setAttribute('aria-pressed',String(mode==b.dataset.filter));
}
for(const b of buttons)b.onclick=()=>{mode=b.dataset.filter;select();window.scrollTo(0,0)};
input.oninput=select;select();
</script></body></html>"""


def render():
    verify()
    folder = HOME / MANIFESTS
    data = {row['pair']: row for split in ('train', 'validation')
            for row in records(folder / (split + '.csv'))}
    labels = dict(train='训练', validation='验证', candidate='封存候选')
    cards = []
    for group in records(folder / 'scenes.csv'):
        ids = group['pair1'], group['pair2']
        split = group['split']
        info = '旧实验涉及该场景，限训练' if group['train_only'] == '1' else '组内相关系数 ' + group['rho']
        parts = [
            f'<article data-split="{split}" data-ids="{",".join(ids)}" hidden>',
            f'<div class="bar"><b>{group["scene"]}</b><span class="tag {split}">{labels[split]}</span>',
            f'<span>pair{ids[0]} + pair{ids[1]}</span><small>{info}</small></div>'
        ]
        if split != 'candidate':
            parts.append('<div class="images">')
            for i in ids:
                for side in 'AB':
                    url = escape(data[i][side])
                    label = f'pair{i} · {side}'
                    parts.append(f'<a href="{url}" target="_blank" rel="noopener">'
                                 f'<img data-src="{url}" alt="{label}" loading="lazy">{label}</a>')
            parts.append('</div>')
        else:
            parts.append('<small>暂不展示图像。两个处理版本均已隔离。</small>')
        cards.append(''.join(parts) + '</article>')
    page = PAGE.replace('__CARDS__', '\n'.join(cards))
    out = HOME / 'index.html'
    if not out.exists():
        with out.open('x', encoding='utf-8') as f:
            f.write(page)
    elif out.read_text(encoding='utf-8') != page:
        raise FileExistsError(str(out))
    print(out)


if __name__ == '__main__':
    render()
