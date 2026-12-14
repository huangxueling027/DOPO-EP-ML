"""Check the final freeze or run its inherited primary procedure after separate approval."""
from argparse import ArgumentParser
import sys

from freeze_training_search import FILES, HERE, M02, verify_frozen


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Verify input hashes only")
    mode.add_argument("--run-authorized", action="store_true",
                      help="Run primary training only after a separate explicit user authorization")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 6))
    args = parser.parse_args()
    config, digest = verify_frozen()
    if args.check:
        print(f"Verified {config['Verified_Primary_Fold_Cases']} final cases, no model fits, SHA256 {digest}")
        return

    # Rebind immutable runner inputs to the new freeze directory. Its existing
    # checkpoints and output directory are never referenced or modified.
    sys.path.insert(0, str(M02))
    import m02_train
    m02_train.HERE = HERE
    m02_train.FILES = FILES

    m02_train.frozen_inputs = verify_frozen
    with m02_train.exclusive_run():
        m02_train.run(args.workers)


if __name__ == "__main__":
    main()
