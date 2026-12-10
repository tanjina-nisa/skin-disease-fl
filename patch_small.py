import sys, os, shutil, py_compile
p = sys.argv[1] if len(sys.argv) > 1 else "."
m = os.path.join(p, "model.py"); c = os.path.join(p, "config.py")
ms = open(m, encoding="utf-8").read(); cs = open(c, encoding="utf-8").read()
if "convnext_small" in ms and "convnext_small" in cs:
    print("Already patched."); sys.exit()
a = '        else:\n            raise ValueError(f"Unknown BACKBONE: {name}")'
assert ms.count(a) == 1, "model.py anchor not found"
new = ('        elif name == "convnext_small":\n'
       '            from torchvision.models import convnext_small, ConvNeXt_Small_Weights\n'
       '            backbone = convnext_small(weights=ConvNeXt_Small_Weights.IMAGENET1K_V1)\n'
       '            self.features = backbone.features\n'
       '            self.norm     = backbone.classifier[0]\n')
ms = ms.replace(a, new + a)
b = '"convnext_tiny": 768}[BACKBONE]'
assert cs.count(b) == 1, "config.py anchor not found"
cs = cs.replace(b, '"convnext_tiny": 768, "convnext_small": 768}[BACKBONE]')
for f in (m, c):
    if not os.path.exists(f + ".bak_small"): shutil.copy(f, f + ".bak_small")
open(m, "w", encoding="utf-8").write(ms); open(c, "w", encoding="utf-8").write(cs)
py_compile.compile(m, doraise=True); py_compile.compile(c, doraise=True)
print("OK: convnext_small added to", p)