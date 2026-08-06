"""提取 Demo 拍照参数默认值（grabdpi/jpgquality/tiffcompress/grabimage）。"""
import re

html = open("output/czur_demo.html", encoding="utf-8").read()

for fid in ["grabdpi", "jpgquality", "tiffcompress", "grabimage", "license"]:
    m = re.search(r'id="' + fid + r'"[^>]*value="([^"]*)"', html)
    print(f"{fid} 默认值: {m.group(1) if m else 'N/A'}")

# tiffcompress 选项
m = re.search(r'id="tiffcompress".*?</select>', html, re.S)
if m:
    opts = re.findall(r"<option[^>]*>([^<]*)</option>", m.group(0))
    print("tiffcompress 选项:", opts)
