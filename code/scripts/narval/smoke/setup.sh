#!/bin/bash
# usage: setup.sh <name> <full_name> <sha> <date> <method>   (run on login node)
set -u
R=$SCRATCH/rg5-smoke; cd $R
name=$1; fn=$2; sha=$3; date=$4; method=$5
mkdir -p $name; cd $name
[ -d repo ] || git clone -q https://github.com/$fn repo
git -C repo checkout -q $sha || exit 1
rm -rf venv
cat > install.sh <<IN
set -ex
export UV_CACHE_DIR=$R/uv-cache UV_LINK_MODE=copy UV_PYTHON=/usr/local/bin/python3 UV_PYTHON_DOWNLOADS=never
UV=$R/uvtool/bin/uv
cd $R/$name/repo
case "$method" in
 uv-sync) UV_PROJECT_ENVIRONMENT=$R/$name/venv \$UV sync --exclude-newer $date --all-extras --dev ;;
 editable*) \$UV venv $R/$name/venv; \$UV pip install --python $R/$name/venv/bin/python --exclude-newer $date -e ".[test,dev]" ;;
 requirements*) \$UV venv $R/$name/venv; \$UV pip install --python $R/$name/venv/bin/python --exclude-newer $date -r requirements.txt ;;
esac
\$UV pip install --python $R/$name/venv/bin/python --exclude-newer $date pytest
IN
t0=$(date +%s)
apptainer exec --cleanenv -B $R $R/base.sif bash install.sh > install.log 2>&1; rc=$?
t1=$(date +%s)
echo "$name rc=$rc wall=$((t1-t0))s du=$(du -sh venv | cut -f1) files=$(find venv | wc -l)"
