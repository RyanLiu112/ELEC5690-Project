#!/bin/bash
set -euo pipefail
# Official TriALS Docker contract:
#   $1 = path to headerless CSV of test case identifiers
#   $2 = input directory containing <ID>_0000.nii.gz
#   $3 = output directory where binary <ID>.nii.gz masks will be written
python /user/main.py "$1" "$2" "$3"
