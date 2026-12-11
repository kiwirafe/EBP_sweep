from pathlib import Path
from datetime import datetime
from contextlib import redirect_stdout, redirect_stderr
import csv
import sys
import traceback


REFERENCE_PERIODS = {
    "TIC 123951716": 23.1065,
    "TIC 81741369": 10.0920,
    "TIC 293225466": 129.3214,
    "TIC 457579488": 14.6925,
    "TIC 158330804": 11.355,
    "TIC 286310830": 8.3687,
    "TIC 274182408": 6.554,
    "TIC 292357653": 23.1476,
    "TIC 124282654": 11.3293,
    "TIC 51629874": 6.465,
    "TIC 396170777": 6.5656,
    "TIC 56023695": 8.177,
    "TIC 253270207": 6.106,
    "TIC 82893635": 28.5504,
    "TIC 146204045": 14.192,
    "TIC 283651681": 7.622,
    "TIC 61656788": 4.3028,
    "TIC 444544588": 16.349,
    "TIC 139699256": 5.952,
    "TIC 252497283": 5.0403,
    "TIC 196989952": 7.281,
    "TIC 167699456": 18.743,
    "TIC 343127696": 4.672,
    "TIC 115396972": 19.809,
    "TIC 399127035": 5.448,
    "TIC 355503224": 6.9247,
    "TIC 95622298": 4.5123,
    "TIC 64366964": 4.459,
    "TIC 291751499": 5.1957,
    "TIC 198242678": 4.6298,
    "TIC 84546771": 4.2837,
    "TIC 167756615": 19.181,
    "TIC 441496809": 5.7542,
    "TIC 165615442": 5.475,
    "TIC 121092916": 8.2198,
    "TIC 342356517": 11.9666,
}

TIC_LIST = list(REFERENCE_PERIODS.keys())

QUALITY_BITMASK = "default"

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Tee:
    """Write output to both the terminal and a log file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, message):
        for stream in self.streams:
            stream.write(message)
            stream.flush()

        return len(message)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def __getattr__(self, name):
        return getattr(self.streams[0], name)


def run_experiment(run_dir):

    # Import after output redirection so that package
    # initialization messages are also captured.
    from EBP_sweep import config
    from EBP_sweep.pipeline import run_many

    print(f"Run directory: {run_dir}")
    print(f"Number of targets: {len(TIC_LIST)}")
    print(f"Quality bitmask: {QUALITY_BITMASK}")

    summary = []

    for index, tic_id in enumerate(TIC_LIST, start=1):

        # Create a separate directory for each system
        target_dir = run_dir / tic_id.replace(" ", "")
        target_dir.mkdir(parents=True, exist_ok=True)

        # Redirect all pipeline outputs
        config.OUTPUT_DIR = str(target_dir)

        print(f"\n{'=' * 50}")
        print(f"[{index}/{len(TIC_LIST)}] Processing {tic_id}")
        print(f"Time: {datetime.now():%Y-%m-%d %H:%M:%S}")
        print(f"Output: {target_dir}")
        print(f"{'=' * 50}\n")

        # Retain run_many's existing error handling
        results = run_many(
            [tic_id],
            quality_bitmask=QUALITY_BITMASK
        )

        target = results[tic_id]

        row = {
            "tic_id": tic_id,
            "status": "failed",
            "quality_bitmask": QUALITY_BITMASK,
            "P_TLS": None,
            "P_primary": None,
            "P_secondary": None,
            "delta_P_seconds": None,
            "primary_method": None,
            "secondary_method": None,
            "error": None,
        }

        if target is not None:
            row["P_TLS"] = target.P_TLS

        if target is not None and target.oc is not None:
            p_primary = target.oc["P_primary_new"]
            p_secondary = target.oc["P_secondary_new"]

            row.update({
                "status": "success",
                "P_primary": p_primary,
                "P_secondary": p_secondary,
                "delta_P_seconds": (
                    (p_secondary - p_primary) * 86400
                ),
                "primary_method": target.best_primary_method,
                "secondary_method": target.best_secondary_method,
            })

            print(
                f"{tic_id}: "
                f"P_primary={p_primary:.6f} d, "
                f"P_secondary={p_secondary:.6f} d"
            )

        else:
            row["error"] = (
                target.error_message
                if target is not None
                else "Unhandled exception; see Data/errors.csv"
            )

            print(f"{tic_id}: failed")
            print(f"Error: {row['error']}")
            print(f"Logs: {target_dir / 'Data'}")

        # Compare detected periods against reference periods
        reference = REFERENCE_PERIODS[tic_id]
        row["P_reference"] = reference
        row["TLS_period_error_pct"] = None
        row["TLS_period_ratio"] = None
        row["final_period_error_pct"] = None

        if row["P_TLS"] is not None:
            detected = row["P_TLS"]
            row["TLS_period_error_pct"] = (abs(detected - reference) / reference * 100)
            row["TLS_period_ratio"] = detected / reference

        if row["status"] == "success":
            final_period = (row["P_primary"] + row["P_secondary"]) / 2
            row["final_period_error_pct"] = (abs(final_period - reference) / reference * 100)

        summary.append(row)

        # Update summary after each target so partial results
        # are retained if the experiment is interrupted.
        with open( run_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerows(summary)

    # Calculate experiment statistics
    total = len(summary)
    successful = sum(row["status"] == "success" for row in summary)
    failed = total - successful
    success_rate = successful / total * 100 if total else 0

    print(f"\n{'=' * 50}")
    print("EXPERIMENT SUMMARY")
    print(f"{'=' * 50}")
    print(f"Total targets: {total}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Success rate: {success_rate:.2f}%")

    if failed:
        print("\nFailed targets:")
        for row in summary:
            if row["status"] == "failed":
                print(f"  {row['tic_id']}: {row['error']}")

    print("\nBatch processing completed.")
    print(f"Results saved to: {run_dir}")
    print(f"Summary saved to: {run_dir / 'summary.csv'}")
    print(f"Log saved to: {run_dir / 'output.log'}")


def main():
    start_time = datetime.now()

    # Create a new folder for this experiment
    run_id = start_time.strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = PROJECT_ROOT / "runs" / run_id

    run_dir.mkdir(parents=True, exist_ok=False)

    log_path = run_dir / "output.log"

    # Capture both stdout and stderr while retaining
    # normal terminal output.
    with open(log_path, "w", encoding="utf-8", buffering=1) as log_file:
        stdout_tee = Tee(sys.stdout, log_file)
        stderr_tee = Tee(sys.stderr, log_file)

        with (redirect_stdout(stdout_tee), redirect_stderr(stderr_tee)):
            print(f"{'=' * 50}")
            print("EBP_SWEEP BATCH EXPERIMENT")
            print(f"{'=' * 50}")
            print(f"Experiment started: {start_time}")
            print(f"Log file: {log_path}")

            try:
                run_experiment(run_dir)
            except KeyboardInterrupt:
                print("\nExperiment interrupted by user.")
                return 130
            except Exception:
                print("\nExperiment terminated unexpectedly.")
                traceback.print_exc()
                return 1

            finally:
                end_time = datetime.now()
                elapsed_time = end_time - start_time

                print(f"\n{'=' * 50}")
                print(f"Experiment started: {start_time}")
                print(f"Experiment ended: {end_time}")
                print(f"Total elapsed time: {elapsed_time}")
                print(f"Log file: {log_path}")
                print(f"{'=' * 50}")

    return 0


if __name__ == "__main__":
    sys.exit(main())