"""Create a visual review sheet for the four flagged glioma pairs. No inference."""
import csv
import hashlib
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path('external_data/glioma/audit_v1')

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def main():
    flags = read_csv(ROOT / 'within_cohort_flags.csv')
    manifest = {r['image']: r for r in read_csv(ROOT / 'image_manifest.csv')}
    if len(flags) != 4 or len(manifest) != 495:
        raise ValueError('Expected four flagged comparisons and 495 manifest images.')
    sheet = Image.new('RGB', (1000, 130 + 350 * len(flags)), '#ffffff')
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype('arial.ttf', 20)
        small = ImageFont.truetype('arial.ttf', 16)
    except OSError:
        try:
            font = ImageFont.truetype('DejaVuSans.ttf', 20)
            small = ImageFont.truetype('DejaVuSans.ttf', 16)
        except OSError:
            font = small = ImageFont.load_default()
    draw.text((20, 16), 'Glioma: visual review of flagged image pairs', fill='black', font=font)
    draw.text((20, 49), 'Compare anatomy, lesion location and shape; right image is the reference.', fill='black', font=small)
    draw.text((20, 74), 'Left image is mirrored only when the audit comparison used a horizontal flip.', fill='black', font=small)
    for i, row in enumerate(flags):
        y = 115 + i * 350
        a, b = row['external_image'], row['reference_image']
        flip = row['comparison'] == 'horizontal_flip'
        draw.text((20, y), f"Pair {i+1}: {row['comparison']} | pHash distance {row['phash_hamming']} | SSIM {row['ssim']}", fill='black', font=font)
        for x, name, mirror in [(70, a, flip), (570, b, False)]:
            rec = manifest[name]
            path = ROOT / 'images' / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != rec['sha256'].lower():
                raise ValueError(f'Image hash mismatch: {path}')
            with Image.open(path) as im:
                img = im.convert('RGB')
                if mirror:
                    img = ImageOps.mirror(img)
                img = ImageOps.contain(img, (265, 265), Image.Resampling.NEAREST)
                sheet.paste(img, (x, y+33))
            draw.text((x, y+301), name + (' (mirrored)' if mirror else ''), fill='black', font=small)
            draw.text((x, y+322), 'ID: ' + rec['patient_id'], fill='black', font=small)
        print(f"Pair {i+1}: {a} ({manifest[a]['patient_id']}) vs {b} ({manifest[b]['patient_id']}); SSIM={row['ssim']}")
    out = ROOT / 'glioma_flag_review.png'
    sheet.save(out)
    print('Saved:', out.resolve())
    print('No exclusions or model predictions performed.')

if __name__ == '__main__':
    main()
