# -*- coding: utf-8 -*-
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import config
import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "DejaVu Sans"
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

TTF = r"C:\Windows\Fonts\SNAZANIN.TTF"

def fa(sz=11, w="normal"):
    return FontProperties(fname=TTF, size=sz, weight=w) if os.path.exists(TTF) else FontProperties(size=sz)

INK = "#0F1720"
MUTE = "#33414F"
BRICK = "#7E2E20"
BRICK_ED = "#A85E4B"
NAVY = "#122C47"
NAVY_BG = "#EDF2F8"
NAVY_ED = "#5C7C9C"
GOLD = "#8A6508"
PAPER = "#FCFBF7"

fig, ax = plt.subplots(figsize=(7.0, 5.9))
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")

RX, LX, CW = 52.0, 2.5, 45.5

def box(x, y, w, h, fc, ec, lw=1.2, rad=0.8, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0,rounding_size=%s" % rad,
                                facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z))

def rtl(x_right, y, text, sz=8.6, color=INK, w="normal", z=5):
    ax.text(x_right, y, text, ha="right", va="center", fontproperties=fa(sz, w),
            color=color, zorder=z, linespacing=1.55)

def ctr(x, y, text, sz=9, color=INK, w="normal", z=5):
    ax.text(x, y, text, ha="center", va="center", fontproperties=fa(sz, w),
            color=color, zorder=z, linespacing=1.55)

def down(x, y1, y2, color):
    ax.add_patch(FancyArrowPatch((x, y1), (x, y2), arrowstyle="-|>",
                                 mutation_scale=11, color=color, linewidth=1.4, zorder=6))

for x, t, c in ((RX, "روش ساختارآگاه", BRICK), (LX, "روش والد-فرزند", NAVY)):
    ctr(x + CW / 2, 97.6, t, 13, c, "bold")

# ═══ ورودی ═══
ctr(RX + CW / 2, 93.3, "تکه‌ای از دستورالعمل سازمان", 8.8, MUTE)
box(RX, 74.0, CW, 17.0, PAPER, BRICK_ED)
rtl(RX + CW - 1.8, 82.5,
    "شرایط دریافت کد بورسی\n"
    "ماده ۳: کارگزار باید کپی شناسنامه و کارت ملی را برابر اصل کند.\n"
    "ماده ۴: نماینده کارگزار باید گواهینامه حرفه‌ای داشته باشد.\n"
    "ردیف ۳ ، کارمزد تاخیر در تسویه ، ۰/۲۵ درصد")

ctr(LX + CW / 2, 93.3, "تکه‌ای از متن راهنمای مشتریان", 8.8, MUTE)
box(LX, 74.0, CW, 17.0, PAPER, NAVY_ED)
rtl(LX + CW - 1.8, 82.5,
    "برای خرید در بورس کالا ابتدا باید کد بورسی بگیرید.\n"
    "برای این کار به یک کارگزار مراجعه می‌کنید و مدارک هویتی\n"
    "خود را تحویل می‌دهید. پس از ثبت‌نام، کد شما فعال\n"
    "می‌شود و می‌توانید سفارش خرید ثبت کنید.")

down(RX + CW / 2, 73.4, 70.6, BRICK)
down(LX + CW / 2, 73.4, 70.6, NAVY)
ctr(RX + CW / 2, 68.4, "چهار قطعه، هم‌مرز با ساختار سند", 8.8, MUTE)
ctr(LX + CW / 2, 68.4, "یک والد و سه فرزند؛ فقط فرزندها نمایه می‌شوند", 8.8, MUTE)

# ═══ قطعه‌های ساختارآگاه ═══
SEG = ["عنوان: شرایط دریافت کد بورسی",
       "ماده ۳: کارگزار باید کپی شناسنامه و کارت ملی را برابر اصل کند.",
       "ماده ۴: نماینده کارگزار باید گواهینامه حرفه‌ای داشته باشد.",
       "ردیف ۳ ، کارمزد تاخیر در تسویه ، ۰/۲۵ درصد"]
yy, BHS = 65.6, 6.2
for s in SEG:
    yy -= BHS
    box(RX, yy, CW, BHS, "white", BRICK, 1.4)
    rtl(RX + CW - 1.6, yy + BHS / 2, s)
    yy -= 1.2

# ═══ والد و فرزندها ═══
box(LX, 36.0, CW, 29.6, NAVY_BG, NAVY, 1.6)
ax.text(LX + CW - 1.6, 63.2, "والد: کل متن بالا", ha="right", va="center",
        fontproperties=fa(8.8, "bold"), color=NAVY, zorder=5)
KIDS = ["فرزند ۱: ابتدا باید کد بورسی بگیرید.",
        "فرزند ۲: به کارگزار مراجعه و مدارک هویتی را تحویل می‌دهید.",
        "فرزند ۳: پس از ثبت‌نام کد فعال می‌شود."]
ky = 60.4
for s in KIDS:
    ky -= 6.2
    box(LX + 1.5, ky, CW - 3.0, 6.2, "white", NAVY_ED, 1.1, rad=0.6, z=3)
    rtl(LX + CW - 3.0, ky + 3.1, s, 8.3, z=4)
    ky -= 0.8

# ═══ پرسش ═══
down(RX + CW / 2, 35.4, 32.0, BRICK)
down(LX + CW / 2, 35.4, 32.0, NAVY)
box(17, 25.4, 66, 6.2, "#FAF7F0", GOLD, 1.3)
ctr(50, 28.5, "پرسش: کارگزار چه مدارکی باید دریافت کند؟", 10, INK, "bold")

down(RX + CW / 2, 24.8, 21.4, BRICK)
down(LX + CW / 2, 24.8, 21.4, NAVY)

# ═══ تحویل ═══
ax.text(RX + CW, 19.6, "تحویل به مدل", ha="right", va="center",
        fontproperties=fa(9, "bold"), color=BRICK, zorder=5)
box(RX, 10.6, CW, 7.2, "white", BRICK, 1.7)
rtl(RX + CW - 1.6, 14.2, "ماده ۳: کارگزار باید کپی شناسنامه و کارت ملی را برابر اصل کند.")
ctr(RX + CW / 2, 8.0, "همان قطعه‌ای که پیدا شد: ۷۶ نویسه", 8.8, BRICK, "bold")

ax.text(LX + CW, 19.6, "تحویل به مدل", ha="right", va="center",
        fontproperties=fa(9, "bold"), color=NAVY, zorder=5)
box(LX, 10.6, CW, 7.2, "white", NAVY, 1.7)
rtl(LX + CW - 1.6, 14.2,
    "کل والد: برای خرید در بورس کالا ابتدا باید کد بورسی بگیرید.\n"
    "برای این کار به یک کارگزار مراجعه می‌کنید و مدارک هویتی...", 8.3)
ctr(LX + CW / 2, 8.0, "فرزند ۲ پیدا شد ولی والد رفت: ۲۱۴ نویسه", 8.8, NAVY, "bold")

# ═══ نوار پایانی ═══
box(LX, 1.0, RX + CW - LX, 5.0, "#EDEDE8", "#8E8E85", 1.1)
ctr(50, 3.5,
    "ساختارآگاه واحدِ نمایه و واحدِ تحویل را یکی نگه می‌دارد؛ "
    "والد-فرزند روی فرزند جست‌وجو می‌کند ولی والد را تحویل می‌دهد.", 9.2, INK)

fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
OUT = os.path.join(config.BASE_DIR, "chunk_ablation", "fig_chunk_example.png")
fig.savefig(OUT, dpi=240, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("✓", OUT)
