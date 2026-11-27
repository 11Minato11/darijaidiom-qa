"""Extrait les 91 calligraphies du livre pour l'interface web.

Usage : python src/extract_calligraphy.py [chemin/vers/images_calligraphie_91.zip]
Le zip (non versionné : droit d'auteur) est attendu par défaut dans data/source/. Les images sont écrites dans
app/static/calligraphy/ ; sans elles, l'application fonctionne mais n'affiche pas la calligraphie.
"""
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "source" / "images_calligraphie_91.zip"
out = ROOT / "app" / "static" / "calligraphy"
out.mkdir(parents=True, exist_ok=True)
n = 0
with zipfile.ZipFile(src) as z:
    for info in z.infolist():
        m = re.fullmatch(r"(?:.*/)?(BPM-\d{3}\.jpg)", info.filename)  # noms attendus seulement (pas de chemin arbitraire)
        if m:
            (out / m.group(1)).write_bytes(z.read(info))
            n += 1
print(f"{n} images -> {out.relative_to(ROOT)}")
