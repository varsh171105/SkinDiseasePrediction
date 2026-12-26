"""Run the whole workflow: python run_pipeline.py [--skip-image] [--no-pad]"""
import argparse

from src import (data_validation, external_test, fusion, pad_ufes, recommendation, report,
                 train_image)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-image", action="store_true",
                    help="reuse the saved image feature vector instead of retraining EfficientNet-B0")
    ap.add_argument("--no-pad", action="store_true",
                    help="train on DermatoNet only, and use PAD-UFES-20 just for testing")
    args = ap.parse_args()
    if args.skip_image:
        df = data_validation.load_clean()
    else:
        df = data_validation.run()
        train_image.run(use_pad=not args.no_pad)
    fusion.run()
    recommendation.build_specialist_practice(df[df["fold"] >= 0])
    if pad_ufes.available():
        external_test.run(combined=not args.no_pad)
    report.run()
    print("Done. Metrics: outputs/metrics.json  Figures: docs/figures  App: streamlit run app.py")
