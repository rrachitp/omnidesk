"""Generate the fictional sample library in ``sample_library/``.

Everything here is invented (a small bakery called Lakeside Bakery). Images
are drawn with Pillow so the repository contains no third-party photos; the
"recordings" are WebVTT transcripts, the format meeting apps export. Real
audio files are transcribed locally when faster-whisper is installed.

    python scripts/make_sample_library.py
"""
from __future__ import annotations

import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1] / "sample_library"

DOCS = {
    "lease_agreement.md": """# Shop Lease Agreement - 14 Harbor Street

Landlord: Priya Raman. Tenant: Lakeside Bakery (Maya Chen, owner).

## Term and rent
The lease runs for three years starting 1 March 2026. Monthly rent is $2,850, due on the 5th of each month.
A late fee of $75 applies when rent is more than seven days late. The security deposit is $5,700 (two months).

## Maintenance
The landlord is responsible for the roof, plumbing and the HVAC system. The tenant maintains all kitchen
equipment, including ovens, mixers and the walk-in fridge, and must keep a service record.

## Ending the lease
Either party may end the lease after the first year with 90 days written notice. The tenant may not sublet
without written consent. The shop sign may be changed with the landlord's approval.
""",
    "supplier_contract_millstone.md": """# Supply Agreement - Millstone Flour Co.

Supplier contact: Raj Patel, account manager. Customer: Lakeside Bakery.

## Products and prices
Organic bread flour, 25 kg bag: $38.50. Whole rye flour, 25 kg bag: $44.00. The minimum order is 20 bags.
Prices are locked until 30 June 2027; after that, changes need 60 days written notice.

## Delivery and payment
Deliveries arrive on Tuesdays and Fridays before 7 am. Orders must be placed 48 hours ahead.
Payment terms are net 30 days from the invoice date. Damaged bags are replaced free of charge if reported
within 24 hours of delivery.
""",
    "staff_handbook.md": """# Lakeside Bakery Staff Handbook

## Opening hours
The bakery is open Tuesday to Sunday, 6:30 am to 3:00 pm, and closed on Mondays. Bakers start at 4:00 am.

## Food safety
Fridges must stay at or below 4 °C. Record fridge temperatures in the log every four hours.
Allergen labels are required on every product that contains nuts, sesame or dairy.

## Time off
Full-time staff get 20 paid holiday days per year. Request leave at least two weeks in advance through
the shared calendar. Sick days must be reported to Maya before 5:00 am.

## Uniform
Staff wear the green apron and a hair net in the kitchen. Aprons are washed by the bakery.
""",
    "sourdough_recipe.md": """# Country Sourdough - house recipe

Makes two loaves.

Ingredients: 1000 g bread flour, 750 g water, 200 g active levain, 22 g salt.

Mix the flour and 700 g of the water and rest for 45 minutes (autolyse). Add the levain, then the salt with
the remaining 50 g of water. Bulk ferment for about 4.5 hours at 24 °C with four sets of folds.
Shape, then proof overnight in the fridge. Bake at 250 °C in a Dutch oven: 20 minutes with the lid on,
then 20 minutes with the lid off until deep brown.
""",
}

TRANSCRIPTS = {
    "staff_meeting_2026-11-03.vtt": [
        ("00:00:02.000", "00:00:09.000", "Maya", "Okay, let's start. First thing is the Christmas opening hours."),
        ("00:00:09.500", "00:00:18.000", "Maya", "I'd like us to open on December 24th until 1 pm and stay "
                                                  "closed on the 25th and 26th."),
        ("00:00:18.500", "00:00:24.000", "Tom", "That works for me. We'll need more flour that week though."),
        ("00:00:24.500", "00:00:31.000", "Maya", "Right. Tom, can you order 30 extra bags of bread flour from "
                                                 "Millstone?"),
        ("00:00:31.500", "00:00:35.000", "Tom", "Yes, I'll place the order by Friday."),
        ("00:00:52.000", "00:01:01.000", "Lena", "For the December special I'd like to try cardamom buns, "
                                                 "like the ones we tested in October."),
        ("00:01:01.500", "00:01:08.000", "Maya", "Love it. Let's price them at $4.50 each."),
        ("00:01:40.000", "00:01:49.000", "Lena", "Also, the walk-in fridge was at 6 degrees on Sunday "
                                                 "morning, so I moved the dairy."),
        ("00:01:49.500", "00:01:57.000", "Maya", "Good call. I'll ask the technician to check the fridge "
                                                 "seal this week."),
    ],
    "call_millstone_supplier.vtt": [
        ("00:00:01.000", "00:00:08.000", "Raj", "Hi Maya, it's Raj from Millstone. I wanted to talk about "
                                                "next year's prices."),
        ("00:00:08.500", "00:00:16.000", "Raj", "We're raising bread flour to $41 a bag from January."),
        ("00:00:16.500", "00:00:25.000", "Maya", "Our contract locks the price at $38.50 until June 2027, "
                                                 "so I'd expect that to stay."),
        ("00:00:25.500", "00:00:32.000", "Raj", "You're right, I checked. We'll honour $38.50 until the end "
                                                "of June 2027."),
        ("00:00:40.000", "00:00:49.000", "Raj", "One more thing - during Christmas week the Tuesday delivery "
                                                "moves to Wednesday the 23rd."),
        ("00:00:49.500", "00:00:54.000", "Maya", "Fine, thanks for letting me know."),
    ],
    "voice_memo_oven_repair.vtt": [
        ("00:00:00.500", "00:00:09.000", "Maya", "Note to self about the deck oven. It showed error E07 again "
                                                 "this morning."),
        ("00:00:09.500", "00:00:19.000", "Maya", "Carlos from FixRight came at eleven and replaced the "
                                                 "temperature sensor."),
        ("00:00:19.500", "00:00:27.000", "Maya", "The repair cost $340 and the part has a six month "
                                                 "warranty."),
        ("00:00:27.500", "00:00:34.000", "Maya", "If it happens again, call Carlos on 555-0142."),
    ],
}


def font(size: int, bold: bool = False):
    for name in ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", "arialbd.ttf" if bold else "arial.ttf",
                 "LiberationSans-Bold.ttf" if bold else "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    for p in Path("/usr/share/fonts").rglob("*.ttf"):
        if ("Bold" in p.name) == bold:
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def gradient(w, h, top, bottom):
    img = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(img)
    for y in range(h):
        t = y / h
        d.line([(0, y), (w, y)], fill=tuple(int(top[i] * (1 - t) + bottom[i] * t) for i in range(3)))
    return img


def receipt(path: Path):
    img = Image.new("RGB", (620, 860), (250, 248, 240))
    d = ImageDraw.Draw(img)
    y = 40
    for text, f in [("MILLSTONE FLOUR CO.", font(34, True)), ("12 Mill Road, Riverton", font(22)),
                    ("INVOICE 4471", font(26, True)), ("Date: 14 Nov 2026", font(24)),
                    ("Customer: Lakeside Bakery", font(24))]:
        d.text((310, y), text, fill=(30, 30, 30), font=f, anchor="mt")
        y += 52
    y += 20
    for left, right in [("24 x Organic bread flour 25kg", "924.00"), ("4 x Whole rye flour 25kg", "176.00"),
                        ("Delivery", "0.00")]:
        d.text((40, y), left, fill=(30, 30, 30), font=font(24))
        d.text((580, y), right, fill=(30, 30, 30), font=font(24), anchor="ra")
        y += 50
    d.line([(40, y + 10), (580, y + 10)], fill=(60, 60, 60), width=2)
    y += 40
    d.text((40, y), "TOTAL DUE", fill=(0, 0, 0), font=font(30, True))
    d.text((580, y), "$1,100.00", fill=(0, 0, 0), font=font(30, True), anchor="ra")
    y += 70
    d.text((310, y), "Payment due within 30 days", fill=(60, 60, 60), font=font(22), anchor="mt")
    img.save(path)


def whiteboard(path: Path):
    img = Image.new("RGB", (1000, 680), (236, 238, 236))
    d = ImageDraw.Draw(img)
    d.rectangle([20, 20, 980, 660], outline=(150, 150, 150), width=10)
    d.text((70, 60), "Q1 GOALS", fill=(25, 60, 160), font=font(64, True))
    for i, line in enumerate(["1. Launch the rye loaf", "2. Hire a weekend baker", "3. Wholesale to 3 cafes",
                              "4. New espresso machine"]):
        d.text((90, 190 + i * 100), line, fill=(30, 30, 30) if i % 2 else (180, 30, 30), font=font(48))
    img.save(path)


def flyer(path: Path):
    img = gradient(720, 1000, (124, 58, 237), (219, 39, 119))
    d = ImageDraw.Draw(img)
    rng = random.Random(3)
    for _ in range(40):
        x, y, r = rng.randint(0, 720), rng.randint(600, 1000), rng.randint(10, 26)
        d.ellipse([x - r, y - r, x + r, y + r], fill=(76, 29, 149))
    d.text((360, 120), "SUMMER BERRY", fill="white", font=font(70, True), anchor="mt")
    d.text((360, 210), "FESTIVAL", fill="white", font=font(70, True), anchor="mt")
    d.text((360, 360), "Saturday 18 July", fill=(255, 240, 250), font=font(46), anchor="mt")
    d.text((360, 430), "Lakeside Park", fill=(255, 240, 250), font=font(46), anchor="mt")
    d.text((360, 520), "Pie contest at 2 pm", fill=(255, 240, 250), font=font(40), anchor="mt")
    img.save(path)


def oven_display(path: Path):
    img = Image.new("RGB", (900, 500), (20, 22, 26))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([80, 90, 820, 410], radius=30, fill=(8, 8, 10), outline=(80, 80, 90), width=6)
    d.text((450, 170), "ERR E07", fill=(239, 68, 68), font=font(90, True), anchor="mt")
    d.text((450, 300), "TEMP SENSOR", fill=(239, 68, 68), font=font(52), anchor="mt")
    img.save(path)


def storefront(path: Path):
    img = gradient(1000, 700, (251, 146, 60), (124, 58, 237))
    d = ImageDraw.Draw(img)
    d.rectangle([200, 300, 800, 700], fill=(120, 72, 40))
    d.polygon([(180, 300), (820, 300), (760, 230), (240, 230)], fill=(22, 163, 74))
    d.rectangle([260, 380, 470, 600], fill=(254, 215, 140))
    d.rectangle([530, 380, 740, 700], fill=(70, 40, 20))
    img.filter(ImageFilter.GaussianBlur(1)).save(path)
    path.with_name(path.name + ".txt").write_text(
        "The bakery storefront at sunset, with the new green awning over the window.", encoding="utf-8")


def sticky_note(path: Path):
    img = Image.new("RGB", (700, 560), (60, 64, 72))
    d = ImageDraw.Draw(img)
    d.rectangle([110, 60, 590, 500], fill=(253, 224, 71))
    d.text((350, 140), "Guest WiFi", fill=(30, 30, 30), font=font(54, True), anchor="mt")
    d.text((350, 250), "LakesideGuest", fill=(30, 30, 30), font=font(44), anchor="mt")
    d.text((350, 340), "pw: crumb2026", fill=(30, 30, 30), font=font(44), anchor="mt")
    img.save(path)


def cardamom_buns(path: Path):
    img = gradient(900, 650, (245, 230, 210), (205, 170, 130))
    d = ImageDraw.Draw(img)
    rng = random.Random(7)
    for _ in range(9):
        x, y = rng.randint(120, 780), rng.randint(120, 530)
        d.ellipse([x - 70, y - 55, x + 70, y + 55], fill=(160, 98, 45))
        d.arc([x - 45, y - 32, x + 45, y + 32], 0, 300, fill=(110, 62, 25), width=8)
    img.save(path)
    path.with_name(path.name + ".txt").write_text(
        "Test batch of cardamom buns for the December special, October 2026.", encoding="utf-8")


def main():
    for sub in ("documents", "photos", "recordings"):
        (ROOT / sub).mkdir(parents=True, exist_ok=True)
    for name, text in DOCS.items():
        (ROOT / "documents" / name).write_text(text, encoding="utf-8")
    for name, segs in TRANSCRIPTS.items():
        body = ["WEBVTT", ""]
        for a, b, spk, text in segs:
            body += [f"{a} --> {b}", f"<v {spk}>{text}", ""]
        (ROOT / "recordings" / name).write_text("\n".join(body), encoding="utf-8")
    photos = ROOT / "photos"
    receipt(photos / "receipt_millstone_2026-11-14.png")
    whiteboard(photos / "whiteboard_planning.png")
    flyer(photos / "event_flyer.png")
    oven_display(photos / "IMG_2041.png")
    storefront(photos / "IMG_1987.png")
    sticky_note(photos / "IMG_2102.png")
    cardamom_buns(photos / "IMG_1930.png")
    print(f"Sample library written to {ROOT}")


if __name__ == "__main__":
    main()
