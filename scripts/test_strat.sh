#!/bin/zsh

# runs a single strategy

script=$0

clean=0
epochs=100
jarg=""
config_file=""
short=0
leveraged=0
force_retrain=0

spaces="buy sell"

num_days=180
offset_days=0
start_date=$(date +"%Y%m%d")
end_date="$(date "+%Y%m%d")"

set_start_date () {
  # ndays="$1"

  num_days=$((num_days + offset_days))

  # Get the operating system name
  os=$(uname)

  # Check if the operating system is Darwin (macOS)
  if [ "$os" = "Darwin" ]; then
    # Use the -j -v option for BSD date command
    start_date=$(date -j -v-${num_days}d +"%Y%m%d")
    end_date=$(date -j -v-${offset_days}d +"%Y%m%d")
  else
    # Use the -d option for GNU date command
    start_date=$(date -d "${num_days} days ago " +"%Y%m%d")
    end_date=$(date -d "${offset_days} days ago " +"%Y%m%d")
  fi
}

#set the start and end dates
set_start_date

today=$(date +"%Y%m%d")
timerange="${start_date}-${today}"

default_config="user_data/strategies/config/config.json"

show_usage () {
    cat << END

Usage: zsh $script [options] <group> <strategy>

[options]:  -c | --config      path to config file (default: ${default_config}
            -f | --force-retrain  Delete the existing saved model (if any) before running, forcing a retrain
            -l | --leveraged   Use 'leveraged' config file
            -n | --ndays       Number of days of backtesting. Defaults to ${num_days}
            -o | --offset      Offset testing by this many days (i.e. don't use the last N days). Defaults to 0
                 --short       Use 'short' config file
            -t | --timeframe   Timeframe (YYYMMDD-[YYYMMDD]). Defaults to last ${num_days} days (${timerange})

<group>  Either subgroup (e.g. NNTC) or name of exchange (binanceus, coinbasepro, kucoin, etc)

<strategy>  Name of Strategy

Note that if an exchange is specified, the config file can also be user_data/strategies/<exchange>/config_<exchange>.json
This is for backwards compatibility. Be aware that the script will check for ${default_config} first

END
}

# process options
die() { echo "$*" >&2; exit 2; }  # complain to STDERR and exit with error
needs_arg() { if [ -z "$OPTARG" ]; then die "No arg for --$OPT option"; fi; }

while getopts :c:e:fj:ln:o:st:-: OPT; do
  # support long options: https://stackoverflow.com/a/28466267/519360
  if [ "$OPT" = "-" ]; then   # long option: reformulate OPT and OPTARG
    OPT="${OPTARG%%=*}"       # extract long option name
    OPTARG="${OPTARG#$OPT}"   # extract long option argument (may be empty)
    OPTARG="${OPTARG#=}"      # if long option argument, remove assigning `=`
  fi
  case "$OPT" in
    c | config )     needs_arg; config_file="$OPTARG" ;;
    e | epochs )     needs_arg; epochs="$OPTARG" ;;
    f | force-retrain ) force_retrain=1 ;;
    l | leveraged )  leveraged=1 ;;
    j | jobs )       needs_arg; jarg="-j $OPTARG" ;;
    n | ndays )      needs_arg; num_days="$OPTARG"; set_start_date; if [ "$offset_days" -gt 0 ]; then timerange="${start_date}-${end_date}"; else timerange="${start_date}-${today}"; fi ;;
    o | offset )     needs_arg; offset_days="$OPTARG"; set_start_date; timerange="${start_date}-${end_date}" ;;
    s | short )      short=1 ;;
    t | timeframe )  needs_arg; timerange="$OPTARG" ;;
    ??* )            show_usage; die "Illegal option --$OPT" ;;  # bad long option
    ? )              show_usage; die "Illegal option --$OPT" ;;  # bad short option (error reported via getopts)
  esac
done
shift $((OPTIND-1)) # remove parsed options and args from $@ list


if [[ $# -ne 2 ]] ; then
  echo "ERR: Missing arguments"
  show_usage
  exit 0
fi

group=$1
strategy=$2

strat_dir="user_data/strategies"
config_dir="${strat_dir}/config"
group_dir="${strat_dir}/${group}"
strat_file="${group_dir}/${strategy}.py"
utils_dir="${strat_dir/utils}"

exchange_list=$(freqtrade list-exchanges -1)
if [[ "${exchange_list[@]}" =~ $group ]]; then
  echo "Exchange (${group}) detected - using legacy mode"
  exchange="_${group}"
  config_dir="${group_dir}"
else
  exchange=""
fi


if [[ $short -ne 0 ]] ; then
    config_file="${config_dir}/config${exchange}_short.json"
fi

if [[ leveraged -ne 0 ]] ; then
    config_file="${config_dir}/config${exchange}_leveraged.json"
fi

if [ -z "${config_file}" ] ; then
  config_file="${config_dir}/config${exchange}.json"
fi

if [ ! -f ${config_file} ]; then
    echo ""
    echo "config file not found: ${config_file}" >&2
    echo "(Maybe try using the -c option?)" >&2
    echo ""
    exit 2
fi

if [ ! -d ${group_dir} ]; then
    echo ""
    echo "Strategy dir not found: ${group_dir}" >&2
    echo ""
    exit 2
fi

if [ ! -f  ${strat_file} ]; then
    echo "Strategy file not found: ${strat_file}" >&2
    exit 2
fi


# adjust timerange to make sure there is an end date (which enables caching of data in backtesting)
# a=("${(@s/-/)timerange}")
# start=${a[1]} # don't know why it's reversed
# end=${a[0]}
start=$(echo $timerange | cut -d "-" -f 1)
end=$(echo $timerange | cut -d "-" -f 2)
if [ -z "$end" ]; then
  end="$(date "+%Y%m%d")"
fi
timerange="${start}-${end}"


echo ""
echo "Using config file: ${config_file} and Strategy dir: ${group_dir}"
echo ""

# set up path — `.` (project root) is required so the freqtrade package
# itself resolves; the strategy/utils dirs are needed so per-strategy
# imports work without absolute paths.
oldpath=${PYTHONPATH}
export PYTHONPATH=".:./${group_dir}:./${strat_dir}:./${utils_dir}:${PYTHONPATH}"

# Unbuffer Python stdout so long training loops (per-epoch prints) stream to
# the log/terminal live instead of block-buffering until the process exits.
export PYTHONUNBUFFERED=1

today=`date`
echo $today
echo "Testing strategy:$strategy for exchange:$exchange..."


# force-retrain: remove the existing saved model so the strategy retrains from scratch.
# Feature 030: the model lives where its MODEL KEY resolves (scripts/model_index.py path), not
# necessarily saved_data/<strategy>/ -- delete and later check THAT path.
# A mainline class (no pinned training window) falls back to older weights (keyed / legacy) when
# its mainline weights are gone, so repeat until the resolved path has nothing to load: the last
# path resolved is where training will write.
model_stem=""
if [[ $force_retrain -ne 0 ]]; then
    for attempt in 1 2 3 4; do
        model_stem=$(PYTHONPATH="${strat_dir}:${PYTHONPATH}" python "${strat_dir}/scripts/model_index.py" path "${strategy}" --config "${config_file}" 2>/dev/null | tail -1)
        model_stem="${model_stem%.keras}"
        if [ -z "${model_stem}" ]; then
            echo "test_strat.sh: could not resolve the model path for ${strategy}" >&2
            exit 2
        fi
        removed=0
        for ext in keras sav safetensors joblib; do
            model_file="${model_stem}.${ext}"
            if [ -f "${model_file}" ]; then
                echo "force-retrain: removing ${model_file}"
                rm -f "${model_file}"
                removed=1
            fi
        done
        [[ ${removed} -eq 0 ]] && break
    done
fi

cmd="freqtrade backtesting --cache none  --breakdown month --timerange=${timerange} -c ${config_file} --strategy-path ${group_dir} --strategy-list ${strategy}"
# 073: freqtrade IGNORES a "datadir" key in the config file (only --datadir is honoured), so a config that declares one
# gets it passed explicitly -- otherwise a Kraken-candle config trains on binance.us data. No key -> unchanged command.
cfg_datadir=$(grep -E '^[[:space:]]*"datadir"[[:space:]]*:' "${config_file}" | head -1 | sed -E 's/.*"datadir"[[:space:]]*:[[:space:]]*"([^"]+)".*/\1/')
[ -n "${cfg_datadir}" ] && cmd="${cmd} --datadir ${cfg_datadir}"
#cmd="freqtrade backtesting --breakdown month --timerange=${timerange} -c ${config_file} --strategy-path ${group_dir} --strategy-list ${strategy}"
echo ${cmd}
eval ${cmd}
rc=$?

echo ""

# restore PYTHONPATH
export PYTHONPATH="${oldpath}"

# ---------------------------------------------------------------------------
# EXIT STATUS
#
# Previously this script ended on `echo` and a PYTHONPATH restore, so the
# freqtrade exit status was DISCARDED and the script always returned 0. Callers
# had no way to detect a failed run except by checking for the model artefact by
# hand, which is how several silent failures got as far as being reported as
# results.
#
# Two distinct failures are now reported:
#   rc != 0        freqtrade itself failed (bad config, import error, crash)
#   rc == 3        freqtrade "succeeded" but a model that -f deleted was NOT
#                  recreated, i.e. training did not actually happen. This is the
#                  dangerous case: exit status alone would call it a success and
#                  the next backtest would silently train inside itself.
# ---------------------------------------------------------------------------
if [[ ${rc} -ne 0 ]]; then
    echo "test_strat.sh: freqtrade exited ${rc}" >&2
    exit ${rc}
fi

if [[ $force_retrain -ne 0 ]]; then
    found=0
    for ext in keras sav safetensors joblib; do
        [ -f "${model_stem}.${ext}" ] && found=1
    done
    if [[ ${found} -eq 0 ]]; then
        echo "test_strat.sh: -f was given and no model artefact exists at ${model_stem}.* --" >&2
        echo "               training did NOT complete. Do not treat this run as a success." >&2
        exit 3
    fi
fi

exit 0