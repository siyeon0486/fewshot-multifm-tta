"""연구 동기(Motivation) 그림: 같은 DINOv2 특징 공간을 세 번 그리고 칸마다 한 가지만 바꾼 개념도. 모델 구조는 fig6에 있다.
  (a) 손상: 깨끗한 이미지의 특징은 클래스별로 모여 있지만(클래스 색), 손상되면 가운데로 밀려나 섞인다(회색)
  (b) 기존 TTA: DINOv2 특징 공간에 라벨로 만든 프로토타입이 없고(점선 ?) DINOv2는 고정(❄)
  (c) Ours: 라벨 이미지 평균으로 프로토타입(산호색)을 세우고, DINOv2를 적응시켜(🔥) 특징을 제자리로 당겨 온다
점의 위치는 설명용이다(측정한 t-SNE가 아님). 사진은 실제 데이터: CIFAR-10 test 91번과 그 Gaussian noise(severity 5), 16-shot 라벨 이미지.
글꼴: NanumGothic(한글), Noto Emoji(❄·🔥)가 matplotlib에 있어야 한다.
  python fig_motivation.py [--out 경로]   → experiments/<EXP_NAME>/analysis/figures/fig9_motivation.png
"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle

from config import CFG
from core.data import load_clean_data, load_corruption, kshot_subset
from fig_model import OUT, SEED

plt.rcParams['font.family'] = ['NanumGothic', 'DejaVu Sans']
INK, MUTE = '#111111', '#8c8c8c'
CORAL, CORAL_E = '#f28b8b', '#d95555'                     # 프로토타입 (강조색은 이것 하나)
GRAY_DOT = '#a6a6a6'                                      # 손상으로 섞인 특징
CLS = {'cat': '#4a90d9', 'dog': '#52b57a', 'ship': '#f2a93b'}
CID = {'cat': 3, 'dog': 5, 'ship': 8}
SHOTS = {'cat': (4, 10, 6), 'dog': (0, 10, 2), 'ship': (1, 10, 0)}   # 16-shot subset에서 보여 줄 장 (맨 뒤가 맨 앞에 놓임)
TEST_I, CORR = 91, 'gaussian_noise'

# 칸 안 좌표 (칸 크기 PW × PH)
PW, PH = 49.0, 33.6
CEN = {'cat': (17.5, 23.6), 'dog': (35.0, 23.6), 'ship': (26.5, 6.4)}
NAME = {'cat': (17.5, 30.2), 'dog': (35.0, 30.2), 'ship': (19.6, 8.6)}      # 클래스 이름 자리
MID = np.array([26.5, 16.9])
Q_CLEAN, Q_BAD, Q_OURS = (16.9, 23.0), (27.2, 17.2), (21.2, 21.2)


def scatter(rng, cen, n, sd, dmin, rmax, avoid=()):
    """cen 둘레의 점 n개. 서로 dmin 이상 떨어지고 rmax 안에 있으며 avoid의 (x, y, r)과 겹치지 않는다."""
    P = []
    while len(P) < n:
        p = rng.normal(cen, sd)
        if np.hypot(*(p - cen)) > rmax or any(np.hypot(*(p - q)) < dmin for q in P):
            continue
        if any(np.hypot(p[0] - x, p[1] - y) < r for x, y, r in avoid):
            continue
        P.append(p)
    return np.array(P)


def seg(p, q, r, n=14):
    """선분 p–q를 따라 놓은 (x, y, r) 목록 (scatter의 avoid용)."""
    return [(p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]), r) for t in np.linspace(0, 1, n)]


def arrow(ax, p, q, color=INK, lw=2.0, ls='-', ms=15, z=5, style='-|>', sa=0, sb=0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, ls=ls, zorder=z,
                                 shrinkA=sa, shrinkB=sb, capstyle='butt', joinstyle='miter'))


def dot(ax, p, r, fc, ec=INK, lw=1.6, ls='-', z=6, alpha=None):
    ax.add_patch(Circle(p, r, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z, alpha=alpha))


def photo(ax, im, x, y, s, ec=INK, lw=1.4, z=6):
    ax.imshow(im, extent=(x, x + s, y, y + s), interpolation='nearest', aspect='auto', zorder=z)
    ax.add_patch(Rectangle((x, y), s, s, fc='none', ec=ec, lw=lw, zorder=z + 0.1))


def emoji(ax, x, y, ch, s, color):
    ax.text(x, y, ch, ha='center', va='center', fontsize=s, color=color, fontfamily='Noto Emoji', zorder=8)


def draw(path):
    Xtr, Ytr, Xte, _ = load_clean_data()
    bad = load_corruption(CORR, CFG['SEVERITY'])[0][TEST_I]
    idx = kshot_subset(Ytr, 16, SEED)
    shots = {c: [Xtr[idx[Ytr[idx] == CID[c]][j]] for j in SHOTS[c]] for c in CLS}

    rng = np.random.RandomState(3)
    way = seg(Q_CLEAN, Q_BAD, 1.0)                        # 화살표가 지나는 자리에는 점을 두지 않는다
    for c in CLS:
        way += seg(Q_BAD, CEN[c], 0.9)
    tags = {'cat': seg((8.6, 23.6), CEN['cat'], 1.0), 'dog': seg((41.6, 23.6), CEN['dog'], 1.0),
            'ship': seg((38.4, 6.4), CEN['ship'], 1.0)}       # (c) 라벨 이미지 → 프로토타입 화살표
    clean = {c: scatter(rng, CEN[c], 17, 1.9, 1.15, 4.3, [(*Q_CLEAN, 2.0)] + seg(Q_CLEAN, Q_BAD, 1.0)) for c in CLS}
    near = lambda G: [(p[0], p[1], 1.25) for P in G.values() for p in P]      # 다른 무리의 점과도 겹치지 않게
    mixed, ours = {}, {}
    for c in CLS:
        mixed[c] = scatter(rng, np.array(CEN[c]) + 0.68 * (MID - CEN[c]), 9, 2.3, 1.25, 5.2,
                           [(*Q_BAD, 2.2)] + way + near(clean) + near(mixed))
    for c in CLS:
        ours[c] = scatter(rng, CEN[c], 11, 2.4, 1.25, 4.5, [(*CEN[c], 2.9), (*Q_OURS, 2.1)] + tags[c] + way + near(mixed))

    Wd, Hd = 160, 41.2
    fig = plt.figure(figsize=(Wd / 10, Hd / 10))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
    y0, X = 6.4, (1.2, 55.5, 109.8)
    for x in X:
        ax.add_patch(FancyBboxPatch((x, y0), PW, PH, boxstyle='round,pad=0,rounding_size=2.2', fc='white', ec=INK,
                                    lw=1.8, zorder=1))
    for x in X[:2]:
        arrow(ax, (x + PW + 0.8, y0 + PH / 2), (x + PW + 4.6, y0 + PH / 2), lw=2.6, ms=20)

    def at(k):                                            # 칸 k 안 좌표 → 그림 좌표
        return lambda p: (X[k] + p[0], y0 + p[1])

    # (a) 손상: 클래스별로 모인 특징이 가운데로 밀려나 섞인다
    T = at(0)
    for c in CLS:
        for p in clean[c]:
            dot(ax, T(p), 0.5, CLS[c], ec='none', z=3)
        for p in mixed[c]:
            dot(ax, T(p), 0.5, GRAY_DOT, ec='none', z=3)
        ax.text(*T(NAME[c]), c, ha='center', va='center', fontsize=15,
                weight='bold', color=INK)
    arrow(ax, T(Q_CLEAN), T(Q_BAD), lw=2.6, ms=20, sa=11, sb=11, z=7)
    dot(ax, T(Q_CLEAN), 1.35, CLS['cat'], z=8); dot(ax, T(Q_BAD), 1.35, '#7f7f7f', z=8)
    photo(ax, Xte[TEST_I], *T((2.0, 21.2)), 7.6)
    photo(ax, bad, *T((2.0, 4.4)), 7.6)
    arrow(ax, T((5.8, 20.6)), T((5.8, 12.6)), lw=2.6, ms=20)
    ax.text(*T((7.0, 16.8)), '손상', ha='left', va='center', fontsize=13.5, weight='bold', color=INK)

    # (b) 기존 TTA: 라벨로 만든 프로토타입이 없고(점선 ?) DINOv2는 고정
    T = at(1)
    for c in CLS:
        for p in mixed[c]:
            dot(ax, T(p), 0.5, GRAY_DOT, ec='none', z=3)
        u = (np.array(CEN[c]) - Q_BAD) / np.hypot(*(np.array(CEN[c]) - Q_BAD))      # 점선 + 채운 화살촉
        (ax0, ay0), (ax1, ay1) = T(Q_BAD + 1.6 * u), T(CEN[c] - 4.0 * u)
        ax.plot([ax0, ax1], [ay0, ay1], color=MUTE, lw=1.7, ls=(0, (4, 2.5)), zorder=4)
        arrow(ax, (ax1, ay1), T(CEN[c] - 2.6 * u), color=MUTE, lw=1.0, ms=15, z=4)
        dot(ax, T(CEN[c]), 2.2, 'white', ec=MUTE, lw=1.8, ls=(0, (3.5, 2.2)))
        ax.text(*T(CEN[c]), '?', ha='center', va='center', fontsize=17, weight='bold', color=MUTE, zorder=7)
    dot(ax, T(Q_BAD), 1.35, '#7f7f7f', z=8)
    emoji(ax, *T((4.4, 4.2)), '❄', 19, '#4a90d9')
    ax.text(*T((6.8, 4.1)), 'DINOv2 고정', ha='left', va='center', fontsize=13.5, weight='bold', color=INK)

    # (c) Ours: 라벨 이미지 평균 = 프로토타입, DINOv2 적응으로 특징을 제자리로
    T = at(2)
    stack = {'cat': (1.4, 20.5), 'dog': (41.8, 20.5), 'ship': (38.6, 3.3)}
    for c in CLS:
        for p in mixed[c]:
            dot(ax, T(p), 0.5, '#dcdcdc', ec='none', z=2)
        for p in ours[c]:
            dot(ax, T(p), 0.5, CLS[c], ec='none', z=3)
        dot(ax, T(CEN[c]), 2.1, CORAL, ec=CORAL_E, lw=1.8, z=7)
        ax.text(*T(NAME[c]), c, ha='center', va='center', fontsize=15,
                weight='bold', color=INK)
        sx, sy = stack[c]
        for j, im in enumerate(shots[c]):
            photo(ax, im, *T((sx + 0.7 * j, sy + 1.4 - 0.7 * j)), 4.8, ec=CORAL_E, lw=1.5, z=4 + 0.3 * j)
    for p, q in (((8.5, 23.6), (15.2, 23.6)), ((41.4, 23.6), (37.3, 23.6)), ((38.2, 6.4), (28.8, 6.4))):
        arrow(ax, T(p), T(q), color=CORAL_E, lw=2.0, ms=15, z=6)
    arrow(ax, T(Q_BAD), T(Q_OURS), lw=2.6, ms=20, sa=11, sb=11, z=7)
    dot(ax, T(Q_BAD), 1.35, '#eeeeee', ec=MUTE, lw=1.4, ls=(0, (3, 2)), z=6)
    dot(ax, T(Q_OURS), 1.35, CLS['cat'], z=8)
    emoji(ax, *T((4.4, 4.4)), '🔥', 19, '#f0603a')
    ax.text(*T((6.8, 4.1)), 'DINOv2 적응', ha='left', va='center', fontsize=13.5, weight='bold', color=INK)

    # 칸 아래에는 이름만 둔다 (설명은 캡션에)
    for k, t in enumerate(('(a) 손상된 테스트 이미지', '(b) 기존 TTA (CDIM)', '(c) Ours')):
        ax.text(X[k] + PW / 2, 3.0, t, ha='center', va='center', fontsize=16.5, weight='bold', color=INK)

    ax.set_xlim(0, Wd); ax.set_ylim(0, Hd)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=220, facecolor='white')
    plt.close(fig)
    print('저장:', path)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=f'{OUT}/fig9_motivation.png')
    draw(ap.parse_args().out)
