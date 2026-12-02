"""연구 페이지용 모델 그림: ours = 16장 CLIP 미세조정 + Few-shot DINO head + DINO LayerNorm 적응 + CDIM (2026-11-24 갱신).
논문에서 흔히 쓰는 모양(사다리꼴 인코더, 🔥/❄ 아이콘, ×·⊕, 수평·수직으로 꺾은 연결선)으로 그리고 글자는 모듈 이름만 둔다.
입력·출력 칸에는 실제 이미지와 실제 예측을 넣는다. head 구성은 config.CHOSEN_HEAD(pick_ours.py가 고름)를 따른다.
기존 모델(16장 미세조정 CLIP + CDIM) 대비 새로 들어간 부분(Class Mean·Prototypes·Few-shot DINO Head·adapted DINOv2)은
분홍 강조색으로 칠하고, 모듈 안에는 "(Ours)"를 쓰지 않는다. 범례의 "Ours"가 강조색을 설명한다.
기본 팔레트는 'blue_pink_hl': 기존 모듈은 파랑 계열 하나와 회색으로 작게, 추가한 부분은 분홍 + 굵은 글자 + 연분홍 배경으로 크게.
  python fig_model.py [--recompute] [--out 경로]   → experiments/<EXP_NAME>/analysis/figures/fig6_model_ours.png

그림의 구조 (코드와 같음, core.methods.run_online):
  - CLIP: 라벨 160장으로 미리 미세조정(이미지 LayerNorm + 텍스트로 초기화한 분류기). TTA 중에는 이미지 LayerNorm만 업데이트.
  - DINOv2 두 갈래: CDIM의 cross-covariance 분기는 원래(source) DINO 특징, head는 TTA 중 LayerNorm을 적응시키는 DINO 특징
    (dlnh). 적응한 DINO는 같은 CDIM 손실의 gradient를 head를 거쳐 받는다.
  - head: 라벨 160장의 DINO 특징 클래스 평균(프로토타입). 구성(patch 평균·중심화·좌우반전)은 그림에 적지 않는다.
예측(--recompute, GPU): 손상 4종(유형별 1개)마다 subset 0의 ours로 online TTA를 끝까지 돌린 실제 최종 예측(10,000장)과
  zero-shot CLIP(TTA 없음) 예측. 예시 이미지는 ours가 맞히고 zero-shot CLIP이 틀린 이미지 중 클래스가 겹치지 않는 것을
  스트림 뒤쪽 절반(적응이 진행된 뒤)에서 고른다. 스트림 전체 정확도도 함께 저장한다(RESULTS.md 기록).
결과는 model_fig_preds.json에 저장하고, 다시 그릴 때는 재사용한다(--recompute로 다시 계산).
"""
import os, sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Circle, Rectangle, PathPatch
from matplotlib.path import Path

from config import CFG, CLASSES, CHOSEN_HEAD, J, FT_ITERS
from core.data import load_corruption, kshot_subset, stream_order

OUT = f"{CFG['EXP_ROOT']}/{CFG['EXP_NAME']}/analysis/figures"
PRED_JSON = f'{OUT}/model_fig_preds.json'
CORRS = [('gaussian_noise', 'Gaussian noise'), ('defocus_blur', 'Defocus blur'), ('snow', 'Snow'),
         ('contrast', 'Contrast')]                         # Noise · Blur · Weather · Digital 각 1개 (탐색용 4종)
SEED = 0                                                   # 라벨 subset


def compute_preds():
    """ours(CHOSEN_HEAD, subset 0)로 online TTA를 끝까지 돌린 최종 예측. head 인자는 core.runner와 같은 함수로 만든다."""
    import torch
    from core.runtime import init_runtime, R
    from core.models import load_models, new_classifier
    from core.methods import run_online, get_corruption, get_head_query, clip_image_feats
    from core.runner import _extra_kw_fn
    from core import source as S
    init_runtime(require_gpu=True)
    S.load_clean()
    load_models()
    j = J(16, SEED, iters=FT_ITERS, proto=1.0, proto_src=CHOSEN_HEAD)
    j.pop('methods', None)
    clf, info = S.get_source_model_k(j)
    base = clf.state_snapshot()
    extra = _extra_kw_fn(j)(clf)
    hflags = extra.pop('head_flags', None)
    zs_clf, zs_snap = new_classifier('zeroshot')
    order = stream_order(10000)
    late = set(order[len(order) // 2:].tolist())            # 스트림 뒤쪽 절반
    out = dict(device=R.device, seed=SEED, head=CHOSEN_HEAD, clean_acc_ours_clip=info['src_clean_acc'], corrs={})
    used = set()                                           # 예시 클래스가 겹치지 않게
    for c, _ in CORRS:
        x, y, d = get_corruption(c)
        zs_clf.load_snapshot(zs_snap)                      # CLIP 모델을 공유하므로 zero-shot 상태로 되돌린 뒤 계산
        with torch.no_grad():
            C = clip_image_feats(zs_clf, x).float()
            yc = (C @ zs_clf.class_weights().float().t()).argmax(1).cpu().numpy()
        hkw = {}
        if hflags:
            dln = 'all' if 'dln' in hflags else 'head' if 'dlnh' in hflags else None
            hkw = dict(head_q=None if dln else get_head_query(c, hflags), head_ctr='ctr' in hflags, dino_ln=dln,
                       head_feat='cp' if 'cp' in hflags else 'cls', head_qf='qf' in hflags)
        r = run_online(clf, 'cdim', base, x, y, order, d, **extra, **hkw, keep_pred=True)
        yo = r['pred']
        good = [i for i in np.flatnonzero((yo == y) & (yc != y)) if i in late]
        cand = [i for i in good if y[i] not in used] or good or list(np.flatnonzero(yo == y))
        pick = int(cand[0]); used.add(int(y[pick]))
        out['corrs'][c] = dict(index=pick, label=int(y[pick]), ours=int(yo[pick]), clip=int(yc[pick]),
                               acc_ours=float(r['acc']), acc_clip_noTTA=float((yc == y).mean() * 100))
        print(c, out['corrs'][c], flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(PRED_JSON, 'w') as f:
        json.dump(out, f, indent=1)
    return out


# ---------------- 그리기 (1 unit = 0.1 inch) ----------------
# 색 팔레트 (--palette로 고른다. 기본값은 아래 PALETTE):
#   학회 논문 모델 그림에서 흔한 역할별 색(파랑 = 고정, 주황 = 학습, 초록 = 새로 추가, 노랑 = 손실, 회색 = 그 밖)을
#   draw.io 기본 파스텔보다 한 단계 진하게. 글자는 검정 그대로 읽히는 중간 톤. (채움, 테두리)
#   각 항목: (채움, 테두리). group = CLIP 이미지 인코더 점선, grad = gradient 점선, snow = 눈송이 아이콘
PALETTES = {
    # 파랑 고정, 주황 학습, 분홍 새로 추가, 연노랑 손실, 회색
    'pink': dict(TRAIN=('#fde3cf', '#e07b39'), FROZEN=('#dde8f6', '#4a6fa5'), OURS=('#fbdde3', '#c8374f'),
                 PLAIN=('#efefef', '#6b6b6b'), LOSS=('#fff1cc', '#c79a2b'), GRAD='#e07b39', CLIP_GROUP='#e3a77a',
                 SNOW='#1e88e5'),
    # 'pink'의 색 조합 그대로, 톤만 'mid'만큼 진하게
    'pink_mid': dict(TRAIN=('#fcc9a3', '#d0661f'), FROZEN=('#b9cff0', '#3a5f99'), OURS=('#f5b3c0', '#b8283f'),
                     PLAIN=('#e3e3e3', '#5c5c5c'), LOSS=('#ffe08f', '#b8891a'), GRAD='#d0661f', CLIP_GROUP='#de8f55',
                     SNOW='#1565c0'),
    'mid': dict(TRAIN=('#ffd0a1', '#cc7a00'), FROZEN=('#b3cdf0', '#3d6db5'), OURS=('#b5dfa8', '#4c9a3c'),
                PLAIN=('#e6e6e6', '#555555'), LOSS=('#ffe599', '#c9a227'), GRAD='#cc7a00', CLIP_GROUP='#e09a3e',
                SNOW='#1565c0'),                                       # 역할별 5색
    # 기존 모듈은 파랑 계열 하나(고정 = 옅은 파랑, 학습 = 진한 파랑), 새로 추가한 부분만 코랄, 손실·그 밖은 회색
    'blue_coral': dict(TRAIN=('#bcd4f0', '#2f5f9e'), FROZEN=('#e6eef8', '#7f9cc4'), OURS=('#f9cfc4', '#d0573c'),
                       PLAIN=('#f0f0f0', '#7a7a7a'), LOSS=('#f0f0f0', '#7a7a7a'), GRAD='#2f5f9e',
                       CLIP_GROUP='#7da2d6', SNOW='#4a7fc1'),
    # 고정 = 회색, 학습 = 청록, 새로 추가 = 보라, 손실·그 밖은 회색
    'teal_purple': dict(TRAIN=('#c8e6e3', '#2a8c84'), FROZEN=('#ececec', '#8c8c8c'), OURS=('#e0d1f0', '#7b4fa8'),
                        PLAIN=('#f5f5f5', '#8c8c8c'), LOSS=('#f5f5f5', '#8c8c8c'), GRAD='#2a8c84',
                        CLIP_GROUP='#6fb5ae', SNOW='#4a90d9'),
    # 고정 = 회색, 학습 = 주황, 새로 추가 = 파랑, 손실·그 밖은 회색
    'gray_orange_blue': dict(TRAIN=('#fde0c2', '#d9822b'), FROZEN=('#eceff3', '#8492a6'), OURS=('#cde0f7', '#2c6bb3'),
                             PLAIN=('#f4f4f4', '#888888'), LOSS=('#f4f4f4', '#888888'), GRAD='#d9822b',
                             CLIP_GROUP='#e8a868', SNOW='#5b8fd0'),
}
# 색을 줄인 판:
#   기존 모듈은 모두 같은 회색(고정·학습은 아이콘으로만 구분, 아이콘도 회색), 추가한 부분만 진한 분홍 + 굵은 테두리.
#   DINO로 가는 gradient와 프로토타입 화살표도 분홍(OURS_LINE), CLIP 쪽 gradient는 회색.
PALETTES['mono'] = dict(TRAIN=('#ececec', '#555555'), FROZEN=('#ececec', '#555555'), OURS=('#f3a3b3', '#b8283f'),
                        PLAIN=('#ececec', '#555555'), LOSS=('#ececec', '#555555'), GRAD='#555555',
                        CLIP_GROUP='#9a9a9a', SNOW='#6d6d6d', FLAME=('#4d4d4d', '#c4c4c4'))
# 추가한 부분 뒤에 연분홍 배경(HL)을 까는 판 3개
_HL = ('#fde9ed', '#f0b5c0')                                   # (채움, 테두리)
PALETTES['pink_mid_hl'] = dict(PALETTES['pink_mid'], HL=_HL)   # A: 이전 색 그대로 + 하이라이트
PALETTES['blue_pink_hl'] = dict(TRAIN=('#b9cff0', '#3a5f99'), FROZEN=('#e3ecf8', '#7f9cc4'), OURS=('#f3a3b3', '#b8283f'),
                                PLAIN=('#ececec', '#666666'), LOSS=('#ececec', '#666666'), GRAD='#3a5f99',
                                CLIP_GROUP='#7da2d6', SNOW='#4a7fc1', HL=_HL)  # B: 기존 = 파랑 계열 하나, 손실·그 밖 = 회색
PALETTES['mono_hl'] = dict(PALETTES['mono'], SNOW='#1e88e5', FLAME=('#f4511e', '#ffca28'), HL=_HL)  # C: 회색 + 아이콘만 색
PALETTE = 'blue_pink_hl'            # 기본값 (B)
TRAIN, FROZEN, OURS, PLAIN, LOSS, GRAD, CLIP_GROUP, SNOW = (PALETTES[PALETTE][k] for k in
                                                           ('TRAIN', 'FROZEN', 'OURS', 'PLAIN', 'LOSS', 'GRAD',
                                                            'CLIP_GROUP', 'SNOW'))
FLAME = PALETTES[PALETTE].get('FLAME', ('#f4511e', '#ffca28'))
HL = PALETTES[PALETTE].get('HL')
NOTE = '#4a4a46'


def use_palette(name):
    """그리기 전에 전역 색을 바꾼다."""
    global TRAIN, FROZEN, OURS, PLAIN, LOSS, GRAD, CLIP_GROUP, SNOW, FLAME, HL
    p = PALETTES[name]
    TRAIN, FROZEN, OURS, PLAIN, LOSS = p['TRAIN'], p['FROZEN'], p['OURS'], p['PLAIN'], p['LOSS']
    GRAD, CLIP_GROUP, SNOW = p['GRAD'], p['CLIP_GROUP'], p['SNOW']
    FLAME = p.get('FLAME', ('#f4511e', '#ffca28'))
    HL = p.get('HL')


def trap(ax, x0, x1, yc, h0, h1, style, text, fs=9.5, weight='normal', lw=1.6):
    fc, ec = style
    ax.add_patch(Polygon([(x0, yc - h0 / 2), (x1, yc - h1 / 2), (x1, yc + h1 / 2), (x0, yc + h0 / 2)], closed=True,
                         fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text((x0 + x1) / 2, yc, text, ha='center', va='center', fontsize=fs, weight=weight, linespacing=1.3, zorder=3)


def rbox(ax, x, y, w, h, style, text, fs=9.5, weight='normal', lw=1.6):
    fc, ec = style
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.0', fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, weight=weight, linespacing=1.3, zorder=3)


def group(ax, x, y, w, h, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2', fc='none', ec=color,
                                lw=1.2, ls=(0, (4, 2)), zorder=1))


def flame(ax, cx, by, h):
    """불꽃 아이콘(학습). 바깥 주황 + 안쪽 노랑 물방울."""
    def drop(s, col, dy=0.0):
        w = 0.42 * h * s
        v = [(cx, by + dy), (cx + w, by + dy), (cx + w * 1.1, by + dy + 0.55 * h * s), (cx, by + dy + h * s),
             (cx - w * 1.1, by + dy + 0.55 * h * s), (cx - w, by + dy), (cx, by + dy)]
        codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CURVE4]
        ax.add_patch(PathPatch(Path(v, codes), fc=col, ec='none', zorder=5))
    drop(1.0, FLAME[0]); drop(0.55, FLAME[1], dy=0.05 * h)


def snow(ax, cx, cy, r, col=None):
    col = col or SNOW
    """눈송이 아이콘(동결)."""
    for a in (0, 60, 120):
        t = np.deg2rad(a)
        dx, dy = r * np.cos(t), r * np.sin(t)
        ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy], color=col, lw=1.6, zorder=5, solid_capstyle='round')
        for sgn in (1, -1):                                   # 끝의 작은 가지
            ex, ey = cx + sgn * dx * 0.62, cy + sgn * dy * 0.62
            for b in (35, -35):
                tb = t + np.deg2rad(b) + (np.pi if sgn < 0 else 0)
                ax.plot([ex, ex + 0.38 * r * np.cos(tb)], [ey, ey + 0.38 * r * np.sin(tb)], color=col, lw=1.2, zorder=5)


def circ(ax, cx, cy, r, sym):
    ax.add_patch(Circle((cx, cy), r, fc='white', ec='0.25', lw=1.4, zorder=4))
    ax.text(cx, cy - 0.1, sym, ha='center', va='center', fontsize=14, zorder=5)


def arrow(ax, p0, p1, color='0.25', ls='-', lw=1.3, rad=0.0, ms=11):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=ms, color=color, lw=lw, ls=ls,
                                 connectionstyle=f'arc3,rad={rad}', shrinkA=0.5, shrinkB=0.5, zorder=4))


def line(ax, pts, color='0.25', ls='-', lw=1.3, z=3):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, ls=ls, lw=lw, zorder=z, solid_joinstyle='miter', solid_capstyle='butt')


def link(ax, pts, color='0.25', ls='-', lw=1.3, ms=11):
    """수평·수직 선분을 꺾어 이은 화살표 (마지막 선분에 화살촉)."""
    if len(pts) > 2:
        line(ax, pts[:-1], color, ls, lw)
    arrow(ax, pts[-2], pts[-1], color, ls, lw, ms=ms)


def img(fig, ax, im, x, y, s, edge='0.45'):
    tf = fig.transFigure.inverted()
    (x0, y0), (x1, y1) = tf.transform(ax.transData.transform((x, y))), tf.transform(ax.transData.transform((x + s, y + s)))
    a = fig.add_axes([x0, y0, x1 - x0, y1 - y0])
    a.imshow(im, interpolation='nearest')
    a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values():
        sp.set_color(edge); sp.set_linewidth(0.8)


def draw(preds, path):
    # 크기와 배치
    # 행 높이: 적응 DINO A, 원래 DINO S, CLIP C (TTA 칸), 오프라인 행 Q
    Wd, Hd = 119, 76
    A, S, C, Q = 29.6, 41.0, 53.0, 7.8
    fig = plt.figure(figsize=(Wd / 10, Hd / 10))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, Wd); ax.set_ylim(0, Hd); ax.axis('off')

    # 글자·테두리 크기:
    #   기존 모듈은 상자를 줄이고 글자 OTH, 추가한 모듈은 상자를 키우고 글자 CORE(굵게)·테두리 CLW. 칸 제목 13.5, 주석 8.5
    OTH, CORE, SMALL, TITLE, CLW = 10, 12.5, 8.5, 13.5, 2.0    # (글자 4종, 추가한 모듈 테두리)
    OL = OURS[1]                               # 추가한 부분의 선 색 (DINO로 가는 gradient, 프로토타입 화살표)
    ax.add_patch(FancyBboxPatch((1, 20), Wd - 2, 54.5, boxstyle='round,pad=0,rounding_size=1.5', fc='#fcfcfc', ec='0.8', lw=1))
    ax.add_patch(FancyBboxPatch((1, 1.5), Wd - 2, 17, boxstyle='round,pad=0,rounding_size=1.5', fc='#f5f5f5', ec='0.8', lw=1))
    ax.text(3, 72.1, 'Test-Time Adaptation', fontsize=TITLE, weight='bold', va='center')
    ax.text(3, 16.4, 'Offline: 16 Labeled Images per Class', fontsize=TITLE, weight='bold', va='center')
    if HL:                                     # 추가한 부분 뒤 배경 하이라이트: 적응 DINO → head 행, Class Mean → Prototypes 행
        for (x, y, w, h) in ((21.2, A - 6.4, 43.4, 12.8), (40.0, Q - 5.3, 29.2, 10.6)):
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.4', fc=HL[0], ec=HL[1],
                                        lw=1.0, zorder=1.5))

    # 입력 (실제 CIFAR-10-C, severity 5) 2×2, 가운데를 원래 DINO 행에 맞춤
    ims = {c: load_corruption(c, CFG['SEVERITY'])[0][preds['corrs'][c]['index']] for c, _ in CORRS}
    pos = [(3.0, S + 0.4), (11.2, S + 0.4), (3.0, S - 7.8), (11.2, S - 7.8)]
    for (c, _), (x, y) in zip(CORRS, pos):
        img(fig, ax, ims[c], x, y, 7.6)
    ax.text(10.9, S + 9.5, 'Input', ha='center', fontsize=11.5, weight='bold')

    # 텍스트 프롬프트 → (초기화) 분류기. 분류기는 오프라인에서 미세조정, TTA 중에는 고정
    T = 66.2                                   # 분류기 행
    rbox(ax, 3, T - 2.8, 15.8, 5.6, PLAIN, 'a photo of a\n[CLASS].', fs=OTH)
    ax.texts[-1].set_style('italic')
    rbox(ax, 24, T - 2.8, 14, 5.6, FROZEN, 'Text-initialized\nClassifier', fs=OTH)
    snow(ax, 37.4, T + 2.7, 0.95)
    link(ax, [(18.8, T), (24, T)], color='0.45', ls=(0, (3, 2)))
    ax.text(21.4, T + 1.0, 'init', ha='center', va='bottom', fontsize=SMALL, color=NOTE, style='italic')

    # 인코더 열: 기존(CLIP, DINO source)은 x 24–38로 작게, 추가한 adapted DINO는 x 22–40으로 크게 (가운데 x = 31 같음)
    # CLIP 이미지 인코더 (TTA 중 LayerNorm 업데이트). 학습 여부는 아이콘으로만 표시
    trap(ax, 24, 38, C, 7.6, 5.4, TRAIN, 'CLIP\nImage Encoder', fs=OTH)
    flame(ax, 37.4, C + 2.6, 1.8)

    # DINOv2 두 갈래: source(고정, CDIM 분기) / adapted(LayerNorm 적응, head) — adapted는 추가한 부분이라 강조색
    trap(ax, 24, 38, S, 7.2, 5.0, FROZEN, 'DINOv2\n(source)', fs=OTH)
    snow(ax, 37.4, S + 3.3, 0.95)
    trap(ax, 22, 40, A, 11.0, 8.0, OURS, 'DINOv2\n(adapted)', fs=CORE, weight='bold', lw=CLW)
    flame(ax, 39.3, A + 3.4, 2.2)

    # 입력 → 세 인코더
    line(ax, [(18.8, S), (20.3, S)]); line(ax, [(20.3, A), (20.3, C)])
    link(ax, [(20.3, C), (24, C)]); link(ax, [(20.3, S), (24, S)]); link(ax, [(20.3, A), (22, A)])

    # CLIP 분기: 이미지 × 분류기
    circ(ax, 48, C, 1.6, '×')
    link(ax, [(38, T), (48, T), (48, C + 1.6)])
    link(ax, [(38, C), (46.4, C)])

    # CDIM의 라벨 없는 DINO 분기 / ours head
    rbox(ax, 45, S - 2.8, 17, 5.6, PLAIN, 'Cross-Covariance\nProjection', fs=OTH)
    link(ax, [(48, C - 1.6), (48, S + 2.9)], color='0.45', ls=(0, (3, 2)))
    link(ax, [(38, S), (45, S)])
    rbox(ax, 45, A - 4.8, 18, 9.6, OURS, 'Few-shot\nDINO Head', fs=CORE, weight='bold', lw=CLW)
    link(ax, [(40, A), (45, A)])

    # 앙상블 ⊕ → loss / OLA
    L, O = S + 8.5, S - 7.5                    # loss / OLA 행
    circ(ax, 70, S, 1.9, '+')
    link(ax, [(49.6, C), (70, C), (70, S + 1.9)])
    link(ax, [(62, S), (68.1, S)])
    link(ax, [(63, A), (70, A), (70, S - 1.9)])
    rbox(ax, 79, L - 3.2, 16, 6.4, LOSS, 'Gated Info-Max\nLoss', fs=OTH)
    rbox(ax, 79, O - 3.2, 16, 6.4, PLAIN, 'OLA\nPrediction', fs=OTH)
    line(ax, [(71.9, S), (75, S)]); line(ax, [(75, O), (75, L)])
    link(ax, [(75, L), (79, L)]); link(ax, [(75, O), (79, O)])

    # gradient: loss → CLIP 이미지 인코더(LayerNorm), loss → (head를 거쳐) 적응하는 DINOv2(LayerNorm, 강조색)
    #   화살촉은 사다리꼴 윗변·아랫변(x = 31에서 CLIP 위 C + 3.25, 적응 DINO 아래 A − 4.75)에 닿게
    g_top, g_bot = C + 7.8, A - 7.6
    link(ax, [(87, L + 3.2), (87, g_top), (31, g_top), (31, C + 3.4)], color=GRAD, ls=(0, (5, 3)), lw=1.5, ms=12)
    link(ax, [(95, L), (98.6, L), (98.6, g_bot), (31, g_bot), (31, A - 4.9)], color=OL, ls=(0, (5, 3)), lw=1.9, ms=13)

    # 출력 (같은 이미지 + 실제 예측) 2×2, OLA 화살표가 두 줄 사이를 가리키게. 예측 글자는 색 없이 진한 회색
    yt = O + 3.0
    ax.text(108.8, yt + 9.8, 'Prediction', ha='center', fontsize=11.5, weight='bold')
    opos = [(101, yt), (108.6, yt), (101, yt - 11.5), (108.6, yt - 11.5)]
    for (c, _), (x, y) in zip(CORRS, opos):
        p = preds['corrs'][c]
        img(fig, ax, ims[c], x, y, 7.2)
        ok = p['ours'] == p['label']
        ax.text(x + 3.6, y - 0.4, f"{CLASSES[p['ours']]} {'✓' if ok else '✗'}", ha='center', va='top', fontsize=9.2,
                weight='bold', color='#2b2b2b' if ok else '#c62828')
    link(ax, [(95, O), (100.6, O)])

    # 오프라인: 라벨 이미지 → DINOv2 → 클래스 평균 → 프로토타입, 그리고 같은 이미지로 CLIP 미세조정
    from core.data import load_clean_data
    Xtr, Ytr, _, _ = load_clean_data()
    idx = kshot_subset(Ytr, 16, SEED)
    for k in range(10):
        i = idx[Ytr[idx] == k][0]
        img(fig, ax, Xtr[i], 3 + (k % 5) * 4.4, (Q + 0.2 if k < 5 else Q - 4.2), 4.0, edge='0.6')
    trap(ax, 26.6, 38.4, Q, 6.8, 4.8, FROZEN, 'DINOv2\nImage Encoder', fs=OTH)
    snow(ax, 37.8, Q + 3.2, 0.9)
    link(ax, [(24.8, Q), (26.6, Q)])
    rbox(ax, 41.2, Q - 3.9, 10.2, 7.8, OURS, 'Class\nMean', fs=12, weight='bold', lw=CLW)
    link(ax, [(38.4, Q), (41.2, Q)])
    rbox(ax, 54.2, Q - 4.4, 14, 8.8, OURS, 'Prototypes', fs=13, weight='bold', lw=CLW)
    link(ax, [(51.4, Q), (54.2, Q)])
    link(ax, [(59.5, Q + 4.4), (59.5, A - 4.95)], color=OL, lw=2.0, ms=13)
    F = Q + 6.4                                # CLIP 미세조정 갈래 (DINO 눈송이와 제목 사이)
    line(ax, [(25.9, Q), (25.9, F)]); link(ax, [(25.9, F), (71, F)])
    rbox(ax, 71, F - 2.7, 21, 5.4, TRAIN, 'CLIP Fine-tuning\n(LayerNorm + classifier)', fs=OTH)
    ax.text(81.5, F - 3.4, '→ initial CLIP for TTA', ha='center', va='top', fontsize=SMALL, color=NOTE, style='italic')

    # 범례: TTA 칸 오른쪽 위 (제목과 같은 줄)
    lx, ly = 64, 72.1
    flame(ax, lx, ly - 1.1, 2.2); ax.text(lx + 2.0, ly, 'Trainable (LayerNorm)', va='center', fontsize=10)
    snow(ax, lx + 21.0, ly, 1.1); ax.text(lx + 22.8, ly, 'Frozen', va='center', fontsize=10)
    ax.add_patch(Rectangle((lx + 30.0, ly - 1.0), 2.8, 2.0, fc=OURS[0], ec=OURS[1], lw=CLW))
    ax.text(lx + 33.5, ly, 'Ours', va='center', fontsize=10, weight='bold')
    ax.plot([lx + 39.5, lx + 43.5], [ly, ly], color=GRAD, lw=1.5, ls=(0, (5, 3)))
    ax.text(lx + 44.3, ly, 'Gradient', va='center', fontsize=10)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=220, facecolor='white')
    plt.close(fig)
    print('저장:', path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--recompute', action='store_true')
    ap.add_argument('--out', default=f'{OUT}/fig6_model_ours.png', help='그림 경로 (배치 점검용으로 다른 곳에 그릴 때)')
    ap.add_argument('--palette', default=PALETTE, choices=list(PALETTES))
    a = ap.parse_args()
    use_palette(a.palette)
    if a.recompute or not os.path.exists(PRED_JSON):
        preds = compute_preds()
    else:
        with open(PRED_JSON) as f:
            preds = json.load(f)
    draw(preds, a.out)


if __name__ == '__main__':
    main()
