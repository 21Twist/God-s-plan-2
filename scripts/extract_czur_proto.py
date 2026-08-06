"""从 CZUR Demo HTML 提取协议关键信息。"""
import re

html = open("output/czur_demo.html", encoding="utf-8").read()

print("== 端口定义 ==")
for m in re.finditer(r"var (\w+_svc_port)\s*=\s*(\d+)", html):
    print(" ", m.group(1), "=", m.group(2))

print("\n== grabdevtype 下拉 ==")
m = re.search(r'id="grabdevtype".*?</select>', html, re.S)
print(" ", m.group(0)[:400] if m else "N/A")

print("\n== GrabImage 请求参数 ==")
m = re.search(r"function CZUR_ID_GrabImage\(\)", html)
if m:
    seg = html[m.start():m.start() + 2500]
    jm = re.search(r"var jsonMsg = \{(.*?)\};", seg, re.S)
    print(" ", jm.group(0).replace("\n", " ") if jm else "未找到 jsonMsg")

print("\n== grabcolor 下拉选项 ==")
m = re.search(r'id="grabcolor".*?</select>', html, re.S)
print(" ", re.sub(r"\s+", " ", m.group(0))[:300] if m else "N/A")

print("\n== 连接服务器按钮 onclick ==")
for m in re.finditer(r'value="连接[^"]*"', html):
    print(" ", m.group(0))

for pat in [r"<body[^>]*onload=[\"']([^\"']*)[\"']",
            r"DOMContentLoaded",
            r"window\.onload\s*=\s*function"]:
    for m in re.finditer(pat, html):
        print(" ", m.group(0)[:200].replace("\n", " "))

for fn in ["CZUR_ID_Initialize()", "CZUR_ID_OpenDevice()", "CZUR_ID_GrabBase64_Response",
           "CZUR_ID_BASE64", "CZUR_ID_GrabImage()"]:
    name = fn.replace("()", "")
    m = re.search(r"function " + re.escape(name) + r"\(\)", html)
    if m:
        print("\n=== " + fn + " ===")
        print(html[m.start():m.start() + 1000].replace("\n", " "))
