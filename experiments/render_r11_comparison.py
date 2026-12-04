"""Render measured comparison to portable SVG using only the standard library."""
import json,html
from pathlib import Path
base=Path(__file__).resolve().parent
scale=json.loads((base/'r11_scale_results.json').read_text())['rows']
sci=json.loads((base/'r11_scifact_results.json').read_text())['evidence_rows']
rows=[(x['mode'],x['r10_ms'],x['r11_ms']) for x in scale if x['n']==1000000 and x['mode']!='local']
rows2=[(sci[i]['mode'].split('/')[0],sci[i]['p95_ms'],sci[i+1]['p95_ms']) for i in range(0,len(sci),2)]
parts=['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="610" viewBox="0 0 900 610" font-family="Arial,sans-serif"><rect width="900" height="610" fill="#fff"/>']
def txt(x,y,s,size=13):parts.append(f'<text x="{x}" y="{y}" fill="#172b3a" font-size="{size}">{html.escape(str(s))}</text>')
def chart(rows,y,title):
 txt(26,y,title,19);m=max(max(a,b) for _,a,b in rows)
 for j,(n,a,b) in enumerate(rows):
  yy=y+24+j*60;txt(26,yy+15,n)
  for k,(v,c) in enumerate([(a,'#64748b'),(b,'#087f8c')]):
   w=520*v/m;parts.append(f'<rect x="205" y="{yy+k*23}" width="{w}" height="18" rx="3" fill="{c}"/>');txt(215+w,yy+k*23+14,f'{v:.3f} ms')
chart(rows,34,'1M synthetic records | P50 | identical evidence selection')
chart(rows2,330,'SciFact public corpus | P95 | identical evidence selection')
parts+=['<rect x="26" y="563" width="15" height="15" fill="#64748b"/>','<rect x="115" y="563" width="15" height="15" fill="#087f8c"/>']
txt(47,576,'R10');txt(136,576,'R11');txt(26,599,'Independent protocols; excludes encoding, network and generation. Smaller is faster.',12)
parts.append('</svg>')
(base.parent/'docs'/'r11_comparison.svg').write_text('\n'.join(parts)+'\n')
