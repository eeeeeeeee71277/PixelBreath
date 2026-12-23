# Copyright 2026 PixelBreath contributors. Licensed under the Apache License, Version 2.0.
"""Motion presets for the part rig. Pick the KIND of a part (hair, ribbon, skirt ...); the preset only decides how
soft it is. The motion itself comes from one shared driver (the body: breathing bob + sway) that every part
follows like a spring, so parts lag, overshoot and settle on their own -- there are no phases to tune.

type 'phys'  (physics follow; the part hangs from the arrow's start and trails towards the arrow's end;
  rigid: true = it does not bend, it turns about the arrow's start by the angle the spring lag gives the tip)
  soft    0 = stiff (follows the body almost at once) .. 1 = floppy (slow, overshoots, the tip trails behind)
  amp     strength multiplier (1 = as simulated)
  spread  extra delay across the part's width in seconds (a ripple running along a skirt hem)
type 'swing' (rotation around the pivot, degrees): rigid things -- arms, ears
type 'wave'  (older root-anchored sine; kept for 'float' and for rigs saved before the physics existed)
type 'squeeze' (x: pinch both sides, y: press down, z: push into the picture).
  amount and bulge are pixel distances (-1 = auto bulge), hold is a percentage of the loop, phase is in turns.
"""

_PRESS = {"type": "squeeze", "amount": 3, "bulge": -1, "hold": 25, "phase": 0.0, "lighting": "shade", "layer": "front"}

PRESETS = {
    "strip_wave": {"type":"action", "action":"ribbon", "tile":"曲面波浪", "label":"曲面波浪",
               "layer":"front", "keywords":[], "travel":5, "waves":1, "twist":42,
               "lighting":"shade", "crisp":True, "every":2, "phase":0},
    "ripple": {"type":"action", "action":"ripple", "layer":"front", "tile":"局部拍击",
               "label":"局部拍击", "keywords":[], "radius":32, "rings":5, "force":5, "stop":2,
               "every":2, "spreadHit":45, "retention":60, "phase":0},
    "impact": {"type": "action", "action": "impact", "layer": "front", "tile": "拍击回弹", "label": "拍击回弹",
               "keywords": [], "force": 9, "dwell": 1, "gap": 3, "echoes": 4, "retention": 60, "spreadHit": 70, "phase": 0},
    "hinge": {"type": "action", "action": "hinge", "layer": "front", "tile": "定点屈伸", "label": "定点屈伸", "keywords": [], "pause": 20, "every": 2, "phase": 0, "turn": 24, "joint": 0.5, "focus": 95},
    "curl": {"type": "action", "action": "curl", "layer": "front", "tile": "逐段卷起", "label": "逐段卷起", "keywords": [], "pause": 20, "every": 2, "phase": 0, "turn": 45},
    "flick": {"type": "action", "action": "flick", "layer": "front", "tile": "蓄力甩动", "label": "蓄力甩动", "keywords": [], "pause": 20, "every": 2, "phase": 0, "turn": 28},
    "fan": {"type": "action", "action": "fan", "layer": "front", "tile": "扇形展开", "label": "扇形展开", "keywords": [], "pause": 20, "every": 2, "phase": 0, "distance": 4},
    "extend": {"type": "action", "action": "extend", "layer": "front", "tile": "沿轴伸缩", "label": "沿轴伸缩", "keywords": [], "pause": 20, "every": 2, "phase": 0, "distance": 4},
    "inflate": {"type": "action", "action": "inflate", "layer": "front", "tile": "中段鼓起", "label": "中段鼓起", "keywords": [], "pause": 20, "every": 2, "phase": 0, "distance": 3},
    "sweep": {"type": "action", "action": "sweep", "layer": "front", "tile": "逐格扫光", "label": "逐格扫光", "keywords": [], "pause": 20, "every": 2, "phase": 0, "width": 3},
    "hair_short": {"tile": "轻跟随", "label": "刘海 / 短发", "type": "phys", "soft": 0.35, "amp": 1.0, "spread": 0.0, "layer": "front",
                   "keywords": ["刘海", "短发", "bangs", "hair"], "hint": "紧跟身体，末端慢半拍。适合刘海、短发、蝴蝶结"},
    "hair_long": {"tile": "飘动", "label": "长发 / 马尾", "type": "phys", "soft": 0.65, "amp": 0.7, "spread": 0.0, "layer": "back",
                  "keywords": ["长发", "马尾", "辫", "ponytail", "tail"], "hint": "末端拖在后面，会甩过头再回来。适合长发、马尾、披风"},
    "bow": {"label": "蝴蝶结 / 发饰", "type": "phys", "soft": 0.2, "amp": 1.0, "spread": 0.0, "layer": "back",
            "keywords": ["蝴蝶结", "发饰", "结", "bow"], "hint": "很硬：只比身体慢一拍"},
    "ribbon": {"tile": "长飘", "label": "丝带 / 飘带", "type": "phys", "soft": 0.8, "amp": 0.85, "spread": 0.0, "layer": "front",
               "keywords": ["丝带", "飘带", "缎带", "ribbon"], "hint": "很软，飘得最久。适合丝带、飘带"},
    "skirt": {"tile": "裙摆", "label": "裙摆 / 下摆", "type": "phys", "hem": True, "soft": 0.5, "amp": 1.0, "spread": 0.25, "layer": "front",
              "keywords": ["裙", "下摆", "skirt", "hem"], "hint": "下摆沿宽度依次起伏。适合裙子、衣摆"},
    "cape": {"label": "披风 / 长摆", "type": "phys", "soft": 0.75, "amp": 1.0, "spread": 0.1, "layer": "back",
             "keywords": ["披风", "尾", "长摆", "cape", "cloak"], "hint": "偏软的拖尾"},
    "ahoge": {"tile": "呆毛", "label": "呆毛 / 触角", "type": "phys", "soft": 0.45, "damp": 0.16, "amp": 1.1, "spread": 0.0, "layer": "front",
              "keywords": ["呆毛", "触角", "ahoge", "antenna"], "hint": "根部硬、梢弹得久，晃几下才停。适合呆毛、触角"},
    "pendulum": {"tile": "挂饰", "label": "挂饰 / 铃铛", "type": "phys", "rigid": True, "soft": 0.5, "damp": 0.12, "amp": 0.7, "max_deg": 18, "layer": "front",
                 "keywords": ["挂饰", "铃", "耳坠", "吊坠", "charm", "bell", "pendant"], "hint": "像钟摆来回晃，慢慢衰减。适合铃铛、耳坠、吊坠"},
    "cape3d": {"tile": "立体飘", "label": "披风 / 围巾（立体）", "type": "phys", "soft": 0.75, "amp": 0.9, "spread": 0.1, "depth": 0.8, "layer": "back",
               "keywords": ["围巾", "scarf"], "hint": "大幅度飘，还会朝前后甩（假 3D）。适合披风、围巾、长飘带"},
    "float": {"tile": "浮动", "label": "漂浮物 / 爱心", "type": "wave", "amp": 0.0, "lift": 1.4, "freq": 1, "phase": 0.0, "kax": 0.0, "ktan": 0.0, "pw": 0.0, "axis": 90, "layer": "front",
              "keywords": ["漂浮", "爱心", "float", "heart"], "hint": "整体上下缓缓浮动，不跟随身体。适合爱心、光点"},
    "ear_twitch": {"tile": "抖动", "label": "耳朵抖动", "type": "swing", "amp": 7, "freq": 1, "phase": 0.0, "lag": 0.0, "gain": 1.0, "segments": 1, "shape": "pulse", "layer": "back",
                   "keywords": ["耳", "ear"], "hint": "大部分时间不动，偶尔抖两下。适合耳朵"},
    "wave": {"tile": "摆动", "label": "挥手 / 摆臂", "type": "phys", "rigid": True, "soft": 0.3, "amp": 0.5, "spread": 0.0, "layer": "front",
             "keywords": ["臂", "手", "arm", "hand"], "hint": "不会弯的东西（手臂、尾巴根）：绕固定点整体转，由身体的呼吸和晃动带动。适合手臂"},
    "head": {"tile": "头部微动", "label": "头部（整个头）", "type": "head", "lag": 1, "nod": 1, "sway": 0, "phase": 0.0, "layer": "front",
             "keywords": ["头部", "脑袋", "head"], "hint": "头比身体慢半拍、呼气时轻轻往下点；挂在头上的头发、耳朵、发饰会跟着头走"},
    "blink": {"tile": "眨眼", "label": "眨眼", "type": "blink", "look": "both", "amp": 0, "freq": 1, "phase": 0.0, "lag": 0.0, "gain": 1.0, "segments": 1, "layer": "front",
              "keywords": ["眼", "eye"], "hint": "自动闭眼再睁开。部件要选在两只眼睛上", "eye": True},
    "blink_slow": {"tile": "慢眨", "label": "慢眨", "type": "blink", "style": "slow", "eye": True, "layer": "front", "keywords": [], "hint": "眼睛慢慢闭上、慢慢睁开"},
    "blink_double": {"tile": "连眨", "label": "连眨", "type": "blink", "style": "double", "eye": True, "layer": "front", "keywords": [], "hint": "连眨两下（循环要 8 帧以上）"},
    "blink_sleepy": {"tile": "困倦眼", "label": "困倦眼", "type": "blink", "style": "sleepy", "eye": True, "layer": "front", "keywords": [], "hint": "平时半睁着，偶尔闭上"},
    "twinkle": {"tile": "闪光", "label": "闪光 / 闪烁", "type": "twinkle", "rate": 2, "phase": 0.0, "layer": "front",
                "keywords": ["闪", "高光", "宝石", "星", "gem", "star", "spark"], "hint": "高光、宝石、星星一闪一闪（只换成调色板里更亮的颜色）"},
    "squeeze": {**_PRESS, "axis": "x", "tile": "横向夹紧", "label": "挤压回弹", "keywords": ["挤压", "squeeze"]},
    "press": {**_PRESS, "axis": "y", "tile": "向下压扁", "label": "向下压扁", "keywords": ["压扁"]},
    "dent": {**_PRESS, "axis": "z", "tile": "正面按压", "label": "正面按压", "keywords": ["按压"]},
    "none": {"tile": "不动", "label": "不动", "type": "none", "amp": 0, "freq": 1, "phase": 0.0, "lag": 0.0, "gain": 1.0, "segments": 1, "layer": "front", "keywords": [], "hint": ""},
    # legacy keys (older saved rigs)
    "hair_sway": {"label": "头发摆动（旧）", "type": "swing", "amp": 3, "freq": 1, "phase": -0.9, "lag": -0.7, "gain": 1.3, "segments": 3, "layer": "back", "keywords": []},
    "cloth_sway": {"label": "衣服摆动（旧）", "type": "swing", "amp": 2.5, "freq": 1, "phase": -0.5, "lag": -0.5, "gain": 1.3, "segments": 2, "layer": "front", "keywords": []},
}

# the generic default for a part whose kind is not known yet
DEFAULT_MOTION = {"type": "phys", "soft": 0.5, "amp": 1.0, "spread": 0.0}
# global: breathing (everything above `below_row` moves up by `amp` rows) and the virtual sway that drives the parts
BREATHE_DEFAULT = {"on": True, "below_row": 86, "amp": 1, "phase": -0.4}
SWAY_DEFAULT = 3.0

# Whole-character styles: one click sets the tempo (frames / fps), the strength of the body sway and of every part, and how
# often the eyes blink. `amp` multiplies every part's own strength, `soft` shifts its softness (+ = floppier).
# The loop must be a multiple of `blink` frames; with 12-24 frames one blink per loop (calm) .. two (sleepy).
STYLES = {
    "calm": {"label": "安静", "hint": "呼吸平缓，头发和衣摆只轻轻动，2 秒一循环", "frames": 16, "fps": 8, "sway": 1.0, "bob_amp": 1,
             "amp": 0.7, "soft": 0.0, "blink": 16, "wind": 0.5},
    "lively": {"label": "活泼", "hint": "节奏快，晃动大，发梢甩得更明显", "frames": 12, "fps": 14, "sway": 3.0, "bob_amp": 1,
               "amp": 1.25, "soft": -0.1, "blink": 12, "wind": 1.0},
    "sleepy": {"label": "困倦", "hint": "很慢的起伏，部件松软地拖着，眨眼更频繁，4 秒一循环", "frames": 24, "fps": 6, "sway": 1.5, "bob_amp": 1,
               "amp": 0.9, "soft": 0.15, "blink": 12, "wind": 0.0},
}

# One tile per ALGORITHM. Hair, ribbon, skirt, tail, ahoge, bell ... are all "follow": the same spring, only the numbers differ
# (softness, amplitude, ringing, ripple, depth), so they are sliders under ONE tile, not twelve tiles that look alike.
ALGOS = {
    "ribbon": {"tile":"曲面波浪", "hint":"从固定端向末端画箭头。细发丝自动限制压缩，扭转角为上限。"},
    "ripple": {"tile":"局部拍击", "hint":"从固定端拖到受击点。先压住中心，再分圈扩散。建议 32 帧。"},
    "impact": {"tile": "拍击回弹", "hint": "箭头从固定端指向受击端。瞬间压缩后反向回弹，余震逐次减弱。建议使用 24 帧以上。"},
    "hinge": {"tile": "定点屈伸", "hint": "固定第一段，在选定关节弯折。适合手肘、手腕、机械臂。"},
    "curl": {"tile": "逐段卷起", "hint": "根部保持不动，各关节依次卷起。沿发束或缎带画一条骨骼曲线。"},
    "flick": {"tile": "蓄力甩动", "hint": "反向预备，快速甩出，末端晚一拍收住。适合尾巴、发梢。"},
    "fan": {"tile": "扇形展开", "hint": "根部固定，末端向两侧展开。负值收拢。"},
    "extend": {"tile": "沿轴伸缩", "hint": "沿箭头拉长或缩短，根部不动。适合袖口、抽拉机构。"},
    "inflate": {"tile": "中段鼓起", "hint": "固定两端，改变中间宽度。负值收腰。"},
    "sweep": {"tile": "逐格扫光", "hint": "按箭头方向扫过一道亮带，沿用原色板，不移动轮廓。"},
    "follow": {"tile": "物理跟随", "hint": "像弹簧一样跟着身体的呼吸和晃动。头发、丝带、裙摆、尾巴、呆毛、铃铛都用它，区别只在下面的滑块。"},
    "rigid": {"tile": "摆动", "hint": "不会弯的东西绕一个固定轴整体转，转多少由身体的呼吸和晃动带动。适合手臂。固定轴在图上用圆圈标出，可以拖动。"},
    "pulse": {"tile": "抖动", "hint": "大部分时间不动，偶尔抖两下，绕固定轴。适合猫耳。"},
    "float": {"tile": "浮动", "hint": "整体上下缓缓浮动，不跟随身体。适合爱心、光点。"},
    "twinkle": {"tile": "闪光", "hint": "高光、宝石、星星一闪一闪（只换成调色板里更亮的颜色）。"},
    "squeeze": {"tile": "横向夹紧", "hint": "两侧往中间夹，上下鼓起。把一起受力的部分圈在同一个部件里。"},
    "press": {"tile": "向下压扁", "hint": "底边固定，顶部往下压，两侧向外鼓起。适合落地回弹。"},
    "dent": {"tile": "正面按压", "hint": "从正面按入，轮廓向四周扩张。打开光影能看到中心凹下去。"},
    "blink": {"tile": "眨眼", "hint": "自动闭眼再睁开，还可以左右瞟一眼（眼神）。部件要选在两只眼睛上，样式可以换。"},
    "head": {"tile": "头部微动", "hint": "整个头作为一块，比身体慢半拍、轻轻点头或左右晃，都是整像素移动，不会糊。头发、耳朵、发饰这些根部在头上的部件会跟着头走，软的还会被头带得甩一下。"},
    "none": {"tile": "不动", "hint": "这个部件不动。"},
}
