#!/bin/bash
# Download the external datasets LocaScope reads, into the layout locascope/paths.py expects ($DATASETS_DIR = $LOCASCOPE_DATA_ROOT/datasets):
#
#   datasets/histoimage.na.icar.cnr.it/{BRACS_WSI,BRACS_RoI,BRACS.xlsx}   BRACS (Brancati et al., Database 2022)      ~ the FTP mirror tree
#   datasets/HyReCo/{HE,CD8,CD45,KI67,PHH3}                                 HyReCo (Lotz et al., JMI 2023)              HyReCo.zip, 250.6 GB
#   datasets/PLISM/{PLISM_sm,PLISM_sm_en.csv,wsi/<stain>_AT2.svs}           PLISM (Ochi et al., Sci Data 2024)          19.2 GB + 13 x ~1.75 GB
#
# A plain script, not a Slurm job: it needs the internet. nano4's compute nodes have none and its login node may not run long programs
# (CLAUDE.md), so run it on a machine with internet (a PC / WSL) and copy the tree over (nano4 data-transfer node, sftp, port 2222).
# Every download resumes (wget -c) and is skipped when its file is already complete; re-running is safe.
#
#   bash deploy/download_datasets.sh plism                  # everything below is optional per dataset
#   BRACS_USER=... BRACS_PASS=... bash deploy/download_datasets.sh bracs
#   HYRECO_URL='<the HyReCo.zip link IEEE DataPort shows after login>' bash deploy/download_datasets.sh hyreco
#   bash deploy/download_datasets.sh plism bracs hyreco     # several in one run
#
# Knobs: LOCASCOPE_DATA_ROOT (default: the folder above this repo, as locascope/paths.py), DATASETS_DIR (overrides the target folder),
#        KEEP_ARCHIVES=0 (delete PLISM_sm.tar.gz / HyReCo.zip after a verified extraction; default 1 = keep),
#        BRACS_HOST (default histoimage.na.icar.cnr.it).
# BRACS downloads the files named in deploy/bracs_files.txt (the ones this project uses: 174 WSIs, 1,683 RoI images, 3 .xlsx,
#        about 307 GB; one path below the FTP root a line). BRACS_LIST=<file> takes another list; BRACS_PARTS="<paths>" mirrors whole
#        folders instead, e.g. BRACS_PARTS="BRACS_WSI BRACS_RoI BRACS.xlsx" for the full release.
# Access: PLISM is open (CC BY 4.0, figshare+). BRACS needs a registration on https://www.bracs.icar.cnr.it, which gives the FTP account.
# HyReCo needs a free IEEE account on https://ieee-dataport.org (DOI 10.21227/pzj5-bs61); the download link it gives is personal and
# expires, so it is passed in, never written here.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${LOCASCOPE_DATA_ROOT:-$(dirname "$REPO")}"
DATASETS_DIR="${DATASETS_DIR:-$DATA_ROOT/datasets}"
KEEP_ARCHIVES="${KEEP_ARCHIVES:-1}"

die() { echo "FAILED: $*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "'$1' is not installed"; }

# fetch <url> <file> [md5]: download with resume; with an md5, skip a complete file and check the result
fetch() {
  local url="$1" out="$2" md5="${3:-}"
  mkdir -p "$(dirname "$out")"
  if [ -n "$md5" ] && [ -f "$out" ] && [ "$(md5sum "$out" | cut -d' ' -f1)" = "$md5" ]; then
    echo "  ok (already there)  ${out#"$DATASETS_DIR"/}"; return 0
  fi
  echo "  downloading         ${out#"$DATASETS_DIR"/}"
  wget -c -q --show-progress -O "$out" "$url"
  if [ -n "$md5" ]; then
    local got; got="$(md5sum "$out" | cut -d' ' -f1)"
    [ "$got" = "$md5" ] || die "md5 of $out is $got, expected $md5: delete the file and re-run"
  fi
  echo "  ok                  ${out#"$DATASETS_DIR"/}"
}

# ---------------------------------------------------------------- PLISM (figshare+ collection 10.25452/figshare.plus.c.6773925)
# PLISM-sm (smartphone photos registered to the 7 scanners, coordinates on the same stain's AT2 slide) and the 13 Aperio AT2 WSIs the
# photos are searched in. md5 values are figshare's computed_md5 (api.figshare.com/v2/articles/<id>/files).
download_plism() {
  local root="$DATASETS_DIR/PLISM" f md5 name url dir
  echo "== PLISM -> $root"
  local -a files=(
    "acedd002c15730331420670738dc2575 PLISM_sm_en.csv 41397675 ."
    "af6bac2cdf8ed7631826d615f841b11a PLISM_sm.tar.gz 41397708 ."
    "d376cbcee7af19f247eaf5de82f1fedf GIV_AT2.svs 44037872 wsi"
    "c4078952eb48561c7aa3ddbf302c3e55 GIVH_AT2.svs 44037860 wsi"
    "023b6848c3931f5896e5bcc0b1e2789b GM_AT2.svs 44037866 wsi"
    "c2ee2d18e4eecde1a9924d9af826ebe2 GMH_AT2.svs 44037857 wsi"
    "b00b22c4bc45785465536927463708a1 GV_AT2.svs 44037863 wsi"
    "b282557029abba8bd6fb6859abc2ff89 GVH_AT2.svs 44032713 wsi"
    "3df48d0f782a064c9972660c3596c508 HR_AT2.svs 44032707 wsi"
    "ab71da92ddcb48e8a892e1e3536b395e HRH_AT2.svs 44032650 wsi"
    "e2e9439fbd644e8946829a7cab02e3ba KR_AT2.svs 44032614 wsi"
    "80c8f7b21223fe3866ad0de47e0ca72f KRH_AT2.svs 44032560 wsi"
    "a3c40d77a0f4832d8eebcb7b85d4bbec LM_AT2.svs 44013006 wsi"
    "212fc1bcceb00fac266a4a99ff93eeff LMH_AT2.svs 44012535 wsi"
    "19ff6516461bf97f985d983fe55e0463 MY_AT2.svs 44012268 wsi"
  )
  for f in "${files[@]}"; do
    read -r md5 name url dir <<< "$f"
    if [ "$name" = "PLISM_sm.tar.gz" ] && [ -f "$root/PLISM_sm/.extracted" ]; then
      echo "  ok (extracted)      PLISM/PLISM_sm"; continue
    fi
    fetch "https://ndownloader.figshare.com/files/$url" "$root/$dir/$name" "$md5"
  done
  if [ ! -f "$root/PLISM_sm/.extracted" ]; then
    echo "  extracting          PLISM_sm.tar.gz (57,902 PNG)"
    tar -xzf "$root/PLISM_sm.tar.gz" -C "$root"
    [ -d "$root/PLISM_sm" ] || die "PLISM_sm.tar.gz did not give a PLISM_sm folder"
    touch "$root/PLISM_sm/.extracted"
    [ "$KEEP_ARCHIVES" = "0" ] && rm -f "$root/PLISM_sm.tar.gz"
  fi
}

# ---------------------------------------------------------------- BRACS (FTP account from the BRACS registration)
download_bracs() {
  : "${BRACS_USER:?BRACS_USER: the FTP user name the BRACS registration gives}"
  : "${BRACS_PASS:?BRACS_PASS: its password}"
  local host="${BRACS_HOST:-histoimage.na.icar.cnr.it}" part
  echo "== BRACS -> $DATASETS_DIR/$host"
  if [ -n "${BRACS_PARTS:-}" ]; then
    for part in $BRACS_PARTS; do
      echo "  mirroring           $host/$part"
      # -r -np: the remote tree under datasets/<host>/ (wget names the top folder after the host); -c resumes a partial file
      wget -c -r -np -nv --user="$BRACS_USER" --password="$BRACS_PASS" -P "$DATASETS_DIR" "ftp://$host/$part"
    done
    return 0
  fi
  local list="${BRACS_LIST:-$REPO/deploy/bracs_files.txt}"
  [ -f "$list" ] || die "no file list $list"
  echo "  downloading         $(grep -c . "$list") files of $list"
  # -x: each file under datasets/<host>/<its path>, as the mirror would put it; -c resumes a partial file and leaves a complete one
  grep . "$list" | sed "s#^#ftp://$host/#" | wget -c -x -nv --user="$BRACS_USER" --password="$BRACS_PASS" -P "$DATASETS_DIR" -i -
}

# ---------------------------------------------------------------- HyReCo (IEEE DataPort, personal expiring link)
download_hyreco() {
  : "${HYRECO_URL:?HYRECO_URL: the HyReCo.zip link IEEE DataPort shows after login (quote it)}"
  local root="$DATASETS_DIR/HyReCo" zip
  zip="$root/HyReCo.zip"
  echo "== HyReCo -> $root"
  need unzip
  if [ -f "$root/.extracted" ]; then echo "  ok (extracted)      HyReCo"; return 0; fi
  fetch "$HYRECO_URL" "$zip"
  unzip -tq "$zip" >/dev/null || die "$zip is incomplete or damaged: re-run to resume, or delete it"
  echo "  extracting          HyReCo.zip"
  unzip -nq "$zip" -d "$DATASETS_DIR"          # the archive's top folder is HyReCo/
  touch "$root/.extracted"
  [ "$KEEP_ARCHIVES" = "0" ] && rm -f "$zip"
}

need wget; need md5sum; need tar
[ $# -gt 0 ] || { sed -n '2,25p' "${BASH_SOURCE[0]}"; exit 2; }
mkdir -p "$DATASETS_DIR"
for ds in "$@"; do
  case "$ds" in
    plism)  download_plism ;;
    bracs)  download_bracs ;;
    hyreco) download_hyreco ;;
    *) die "unknown dataset '$ds' (plism | bracs | hyreco)" ;;
  esac
done
echo "ALL PASS"
