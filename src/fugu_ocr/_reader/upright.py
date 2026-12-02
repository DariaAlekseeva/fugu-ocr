import train2 as T

turn_back = T.turn_back

def upright(net, page_image, dev, half=False, d=None, margin=T.ROT_MARGIN):
    if d is None: d = T.read_page_auto(net, page_image, dev, half)
    if not T.looks_poor(d, page_image, dev): return 0, None, {"checked": False}
    turn, flag, score = T.page_turn(net, page_image, dev, half, margin)
    return turn, flag, {"checked": True, "scores": [round(s, 1) for s in score]}
