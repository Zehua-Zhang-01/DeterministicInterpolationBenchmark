#!/bin/bash
# SpatialInterpBench - Easy Runner Script
# A convenient script to run the spatial interpolation experiments
# Supports both Interactive Mode (no args) and Command-line Mode (with args)

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# Ensure we are running from the project root
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
if [ "$PWD" != "$PROJECT_ROOT" ]; then
    cd "$PROJECT_ROOT"
    echo -e "${BLUE}[INFO]${NC} Switched working directory to project root: $PROJECT_ROOT"
fi

# Global Configuration
PYTHON_CMD=""

# -----------------------------------------------------------------------------
# Utility Functions
# -----------------------------------------------------------------------------

print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

print_header() {
    echo -e "${CYAN}============================================================${NC}"
    echo -e "${CYAN}   $1${NC}"
    echo -e "${CYAN}============================================================${NC}"
}

# Cross-platform open directory
open_result_dir() {
    local dir_path="$1"
    if [ ! -d "$dir_path" ]; then
        return
    fi

    print_info "Opening result directory: $dir_path"
    
    case "$(uname -s)" in
        Darwin*)    open "$dir_path" ;;
        Linux*)     xdg-open "$dir_path" 2>/dev/null || print_warning "Could not open directory (xdg-open not found)" ;;
        CYGWIN*|MINGW*|MSYS*) start "$dir_path" ;;
        *)          print_warning "Unknown OS, please open '$dir_path' manually." ;;
    esac
}

# -----------------------------------------------------------------------------
# Python Environment Checks
# -----------------------------------------------------------------------------

check_python_version() {
    local python_cmd=$1
    local version=$($python_cmd -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>/dev/null)

    if [[ $? -ne 0 ]]; then
        return 1
    fi

    # Extract major.minor version and compare
    local major=$(echo $version | cut -d. -f1)
    local minor=$(echo $version | cut -d. -f2)

    # Check if version is between 3.8 and 3.12 (inclusive)
    if [[ $major -eq 3 && $minor -ge 8 && $minor -le 12 ]]; then
        return 0
    else
        return 1
    fi
}

# Function to check if Python is available (Auto-detect)
detect_python() {
    # Priority: VIRTUAL_ENV, python3.12...python3, python
    
    # 1. Check active virtual environment
    if [[ -n "$VIRTUAL_ENV" ]]; then
        local venv_python="$VIRTUAL_ENV/bin/python"
        if [ -x "$venv_python" ] && check_python_version "$venv_python"; then
            PYTHON_CMD="$venv_python"
            return 0
        fi
    fi

    # 2. Check standard names
    for cmd in python3.12 python3.11 python3.10 python3 python; do
        if command -v $cmd &> /dev/null && check_python_version $cmd; then
            PYTHON_CMD="$cmd"
            return 0
        fi
    done

    return 1
}

# Ensure Python is set
ensure_python() {
    if [ -z "$PYTHON_CMD" ]; then
        if detect_python; then
            local version=$($PYTHON_CMD -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>/dev/null)
            print_info "Using Python: $PYTHON_CMD (version $version)"
        else
            print_error "No compatible Python version found (requires Python 3.8-3.12)"
            print_info "Please install Python 3.10, 3.11, or 3.12"
            exit 1
        fi
    fi
}

# Function to check if package is installed
check_package() {
    # Check if main package can be imported
    if $PYTHON_CMD -c "import spatialinterpbench" &> /dev/null; then
        # Also check if we can import essential dependencies
        if $PYTHON_CMD -c "import numpy; import pandas; import scipy; import sklearn; import matplotlib" &> /dev/null; then
            return 0
        else
            return 1
        fi
    else
        return 1
    fi
}

# Function to check if pip supports --break-system-packages
pip_supports_break_system_packages() {
    ${PYTHON_CMD} -m pip help install | grep -q "break-system-packages"
}

# -----------------------------------------------------------------------------
# Core Operations
# -----------------------------------------------------------------------------

setup_with_venv() {
    local venv_name="venv"
    
    if [ -d "$venv_name" ]; then
        print_warning "Virtual environment '$venv_name' already exists!"
        read -p "Remove and recreate? (y/N): " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            print_info "Using existing virtual environment..."
            return 0
        fi
        rm -rf "$venv_name"
    fi

    print_info "Creating virtual environment..."
    $PYTHON_CMD -m venv "$venv_name"

    if [ $? -ne 0 ]; then
        print_error "Failed to create virtual environment"
        return 1
    fi

    print_success "Virtual environment created successfully!"
    echo
    echo "Please run: source $venv_name/bin/activate"
}

install_package() {
    ensure_python
    
    # Check venv or conda
    if [[ "$VIRTUAL_ENV" != "" ]] || [[ "$CONDA_DEFAULT_ENV" != "" ]] || [[ "$CONDA_PREFIX" != "" ]]; then
        print_info "Installing package..."
        ${PYTHON_CMD} -m pip install -e ".[dev]"
        return $?
    fi

    print_warning "Not running in a virtual environment!"
    # Try install
    if ${PYTHON_CMD} -m pip install -e ".[dev]" 2>/dev/null; then
        print_success "Package installed."
        return 0
    fi

    # Try break-system-packages
    if pip_supports_break_system_packages; then
        print_info "Using --break-system-packages..."
        if ${PYTHON_CMD} -m pip install --break-system-packages -e ".[dev]"; then
            print_success "Package installed."
            return 0
        fi
    fi
    
    # Try env var
    PIP_BREAK_SYSTEM_PACKAGES=1 ${PYTHON_CMD} -m pip install -e ".[dev]"
}

clean_data() {
    print_warning "This will delete all generated data and results!"
    read -p "Are you sure? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        rm -rf monte_carlo_data/ simulation_results/ real_case_results/ fig/ report/ data/
        print_success "Cleaned all output directories"
    fi
}

run_quick() {
    ensure_python
    print_info "Running quick test..."
    $PYTHON_CMD -m spatialinterpbench.commands full --quick-test
    local status=$?
    if [ $status -eq 0 ]; then
        open_result_dir "simulation_results"
    fi
    return $status
}

run_full() {
    ensure_python
    print_info "Running complete experiment..."
    $PYTHON_CMD -m spatialinterpbench.commands full
    local status=$?
    if [ $status -eq 0 ]; then
        open_result_dir "simulation_results"
    fi
    return $status
}

run_real_data() {
    ensure_python
    print_info "Running real data experiment..."
    if [ -z "$1" ] || [ -z "$2" ]; then
        print_error "Usage: ./run.sh real-data <file_path> <field_name>"
        return 1
    fi
    $PYTHON_CMD -m spatialinterpbench.commands real_data "$1" "$2"
    local status=$?
    if [ $status -eq 0 ]; then
        file_name="${1##*/}"
        file_stem="${file_name%.*}"
        $PYTHON_CMD -m spatialinterpbench.commands analyze_real_data "$file_stem" "$2"
        open_result_dir "fig"
    fi
    return $status
}

run_tests() {
    ensure_python
    print_info "Running tests..."
    if [ -f "test_functionality.py" ]; then
        $PYTHON_CMD test_functionality.py
    else
        print_error "test_functionality.py not found"
    fi
}

ensure_installed() {
    if ! check_package; then
        print_warning "Package not installed. Installing..."
        install_package
        if ! check_package; then
            print_error "Installation failed."
            exit 1
        fi
    fi
}

# -----------------------------------------------------------------------------
# Interactive Mode
# -----------------------------------------------------------------------------

interactive_mode() {
    clear
    print_header "SpatialInterpBench Interactive Runner"

    # 1. Python Configuration
    echo
    print_header "Python Environment"

    # Auto detect
    detect_python
    local detected_ver=""
    if [ -n "$PYTHON_CMD" ]; then
        detected_ver=$($PYTHON_CMD -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>/dev/null)
    fi

    echo "1) Auto-detect (Found: ${PYTHON_CMD:-None} $detected_ver)"
    echo "2) Manual Specify"
    read -p "Choice [1-2]: " py_opt

    if [ "$py_opt" == "2" ]; then
        read -p "Enter python path: " PYTHON_CMD
        if ! check_python_version "$PYTHON_CMD"; then
            print_error "Invalid Python version or path."
            exit 1
        fi
    else
        if [ -z "$PYTHON_CMD" ]; then
            print_error "Could not auto-detect Python."
            exit 1
        fi
    fi
    
    print_success "Using Python: $PYTHON_CMD"

    # 2. Mode Selection
    while true; do
        echo
        print_header "Select Experiment Mode"
        echo "  1) Quick Test - Run with small parameters"
        echo "  2) Full Experiment - Run complete benchmark"
        echo "  R) Real Data Experiment - Run on real data"
        echo "  3) Install/Update - Install dependencies"
        echo "  4) Clean - Remove all results"
        echo "  5) Generate Data Only"
        echo "  6) Run Experiment Only"
        echo "  7) Analyze Results Only"
        echo "  8) Run Tests"
        echo "  9) Setup Virtual Environment"
        echo "  0) Exit"
        read -p "Enter choice [0-9, R]: " mode_opt

        case $mode_opt in
            1) 
                ensure_installed
                run_quick 
                ;;
            2) 
                ensure_installed
                run_full 
                ;;
            R|r)
                ensure_installed
                default_path="real_data/Perth.geojson"
                read -p "Enter GeoJSON file path (Enter for default: $default_path): " file_path
                file_path="${file_path:-$default_path}"
                read -p "Enter field name to analyze (leave blank to auto-detect): " field_name
                if [ -z "$field_name" ]; then
                    fields=$($PYTHON_CMD -c "import geopandas as gpd, pandas as pd, sys; gdf=gpd.read_file(sys.argv[1]); cols=[c for c in gdf.columns if c not in ('geometry','mask')]; numeric=[c for c in cols if pd.api.types.is_numeric_dtype(gdf[c])]; pref=[c for c in numeric if c.upper().startswith(('NO2','LST'))]; others=[c for c in numeric if c not in pref]; print('\n'.join(pref + others))" "$file_path")
                    if [ -n "$fields" ]; then
                        echo "Available numeric fields:"
                        select field_opt in $fields; do
                            field_name="$field_opt"
                            break
                        done
                    fi
                fi
                if [ -z "$field_name" ]; then
                    print_error "No numeric field found in $file_path. Please specify."
                else
                    run_real_data "$file_path" "$field_name"
                fi
                ;;
            3) 
                install_package 
                ;;
            4) 
                clean_data 
                ;;
            5) 
                ensure_installed
                $PYTHON_CMD -m spatialinterpbench.commands generate
                ;;
            6) 
                ensure_installed
                $PYTHON_CMD -m spatialinterpbench.commands experiment
                ;;
            7) 
                ensure_installed
                $PYTHON_CMD -m spatialinterpbench.commands analyze
                open_result_dir "interpolation_results"
                ;;
            8) 
                ensure_installed
                run_tests 
                ;;
            9) 
                setup_with_venv 
                ;;
            0) 
                exit 0 
                ;;
            *) 
                print_error "Invalid option" 
                ;;
        esac
        
        echo
        read -p "Press Enter to continue..."
    done
}

# -----------------------------------------------------------------------------
# Command Line Mode
# -----------------------------------------------------------------------------

show_usage() {
    cat << EOF

$(print_info "SpatialInterpBench - A Unified Benchmark for Spatial Interpolation")

${GREEN}USAGE:${NC}
    ./run.sh                  Launch Interactive Mode
    ./run.sh [COMMAND]        Run in Command-line Mode

${GREEN}COMMANDS:${NC}
    quick, q          Run quick test (small parameters)
    full, f           Run complete experiment
    real-data, rd     Run experiment on real data
    install           Install package
    clean, c          Clean all data and results
    generate, gen     Generate data only
    experiment, exp   Run experiments only
    analyze, an       Analyze results only
    setup-venv, sv    Create virtual environment
    test, t           Run functionality tests
    help, h           Show this help message

EOF
}

handle_args() {
    ensure_python
    
    COMMAND="${1:-help}"
    shift

    case $COMMAND in
        quick|q)
            ensure_installed
            run_quick
            ;;
        full|f)
            ensure_installed
            run_full
            ;;
        real-data|rd)
            ensure_installed
            run_real_data "$@"
            ;;
        clean|c)
            clean_data
            ;;
        generate|gen|g)
            ensure_installed
            $PYTHON_CMD -m spatialinterpbench.commands generate "$@"
            ;;
        experiment|exp|e)
            ensure_installed
            $PYTHON_CMD -m spatialinterpbench.commands experiment "$@"
            ;;
        analyze|an|a)
            ensure_installed
            $PYTHON_CMD -m spatialinterpbench.commands analyze "$@"
            open_result_dir "interpolation_results"
            ;;
        install|setup)
            install_package
            ;;
        setup-venv|sv)
            setup_with_venv
            ;;
        test|t)
            ensure_installed
            run_tests
            ;;
        help|h|--help|-h)
            show_usage
            ;;
        *)
            print_error "Unknown command: $COMMAND"
            show_usage
            exit 1
            ;;
    esac
}

# -----------------------------------------------------------------------------
# Main Entry Point
# -----------------------------------------------------------------------------

main() {
    if [ $# -eq 0 ]; then
        interactive_mode
    else
        # For CLI mode, we try to detect python silently first
        detect_python
        handle_args "$@"
    fi
}

main "$@"
