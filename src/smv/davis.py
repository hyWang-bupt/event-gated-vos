"""DAVIS 2017 validation. Only the initial annotation enters inference."""
from pathlib import Path
import numpy as np
from PIL import Image


def davis(root):
    names = (root/'ImageSets/2017/val.txt').read_text().split()
    if len(set(names)) != 30 or len(names) != 30:
        raise ValueError('Expected the 30 DAVIS 2017 val sequences')
    for name in names:
        frames = sorted((root/'JPEGImages/480p'/name).glob('*.jpg'))
        masks = sorted((root/'Annotations/480p'/name).glob('*.png'))
        if len(frames) < 3 or [p.stem for p in frames] != [p.stem for p in masks]:
            raise ValueError(f'DAVIS image/mask mismatch: {name}')
        with Image.open(masks[0]) as im:
            if im.mode not in ('P','L'):
                raise ValueError('Expected indexed DAVIS masks')
            ids = [int(i) for i in np.unique(im) if 0 < i < 255]
        if not ids or ids != list(range(1,len(ids)+1)):
            raise ValueError(f'Unexpected DAVIS IDs: {name}')
        yield name, frames, masks[0], ids


def davis_scores(root,pred):
    from davis2017.evaluation import DAVISEvaluation
    evaluator = DAVISEvaluation(str(root),'semi-supervised','val')
    # The upstream loader derives frame IDs by splitting on literal '/'.
    # On Windows a drive-qualified ID would override the prediction directory.
    for entry in evaluator.dataset.sequences.values():
        entry['masks'] = [Path(p).as_posix() for p in entry['masks']]
    result = evaluator.evaluate(str(pred))
    scores = {}
    for key,j in result['J']['M_per_object'].items():
        f = result['F']['M_per_object'][key]
        scores[key] = {'J':float(100*j),'F':float(100*f),'J&F':float(50*(j+f))}
    return scores


