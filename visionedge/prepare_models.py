"""Prepare optional local model checkpoints; no runtime network inference."""
import argparse
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skip-ocr",action="store_true")
    p.add_argument("--skip-caption",action="store_true")
    args=p.parse_args()
    from .detector import prepare_detector
    from .ocr import prepare as prepare_ocr,prepared as ocr_ready
    from .motion import prepare as prepare_motion
    from .expression import prepare as prepare_expression
    from .scene import prepare_seg,prepare_caption,caption_ready
    from .quality_segmenter import prepare as prepare_quality
    from .visual_search import prepare as prepare_visual_search
    from .video_action import prepare as prepare_action
    prepare_detector()
    if not args.skip_ocr and not ocr_ready():prepare_ocr()
    prepare_motion();prepare_expression();prepare_seg();prepare_quality()
    if not args.skip_caption and not caption_ready():prepare_caption()
    prepare_visual_search();prepare_action()
    print("Requested local models prepared.")
if __name__=="__main__":main()
