#!/bin/bash
CUDA_VISIBLE_DEVICES=-1 .build/debug/agk cross-validate -m qrescal -d deduplicated-dataset.txt -e 16
CUDA_VISIBLE_DEVICES=-1 .build/debug/agk cross-validate -m qrescal -d deduplicated-dataset.txt -e 16 --all-layers
CUDA_VISIBLE_DEVICES=-1 .build/debug/agk cross-validate -m qrescal -d deduplicated-dataset.txt -e 16 --complete-loss
CUDA_VISIBLE_DEVICES=-1 .build/debug/agk cross-validate -m qrescal -d deduplicated-dataset.txt -e 16 --all-layers --complete-loss
CUDA_VISIBLE_DEVICES=-1 .build/debug/agk cross-validate -m qrescal -d deduplicated-dataset.txt -e 32
CUDA_VISIBLE_DEVICES=-1 .build/debug/agk cross-validate -m qrescal -d deduplicated-dataset.txt -e 32 --all-layers
CUDA_VISIBLE_DEVICES=-1 .build/debug/agk cross-validate -m qrescal -d deduplicated-dataset.txt -e 32 --complete-loss
CUDA_VISIBLE_DEVICES=-1 .build/debug/agk cross-validate -m qrescal -d deduplicated-dataset.txt -e 32 --all-layers --complete-loss
