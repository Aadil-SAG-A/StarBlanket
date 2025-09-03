import re
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import configparser
from itertools import cycle
from collections import defaultdict

# --- CONFIGURATION & SETUP ---

def get_config(script_dir):
    """Reads settings from config_mli.ini."""
    config = configparser.ConfigParser()
    config_path = os.path.join(script_dir, 'config_mli.ini')
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found at '{config_path}'. Please create it.")
    config.read(config_path)
    return config

# --- DATA PARSING ---

def parse_deck_output_with_nodes(filepath):
    """
    Parses a .out file, capturing node IDs along with temperatures.
    """
    print(f"🚀 Starting to parse file with node IDs: {filepath}")
    if not os.path.exists(filepath):
        print(f"Error: File not found at '{filepath}'")
        return None

    time_pattern = re.compile(r"^\s*PROBLEM TIME\s+TIMEN\s*=\s*([\d\.]+)")
    submodel_pattern = re.compile(r"^\s*SUBMODEL NAME\s*=\s*([\w\d_]+)")
    # --- EDITED: Regex now captures the Node ID (group 1) and Temperature (group 2) ---
    temp_pattern = re.compile(r"T\s+(\d+)=\s*([\d\.\-E\+e]+)")

    data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    current_time = None
    current_deck = "UNKNOWN"
    current_component = "UNKNOWN"

    with open(filepath, 'r') as f:
        for line in f:
            time_match = time_pattern.search(line)
            if time_match:
                current_time = float(time_match.group(1))
                continue

            submodel_match = submodel_pattern.search(line)
            if submodel_match:
                submodel_name = submodel_match.group(1)
                parts = submodel_name.split('_', 1)
                if len(parts) == 2:
                    current_deck, current_component = parts
                else:
                    current_deck, current_component = "UNKNOWN", submodel_name
                continue

            if current_time is not None:
                # Find all (node_id_str, temp_str) tuples in the line
                node_temps = temp_pattern.findall(line)
                if node_temps:
                    # Convert to (int, float) and store
                    converted_temps = [(int(node), float(temp)) for node, temp in node_temps]
                    data[current_time][current_deck][current_component].extend(converted_temps)

    print("✅ Parsing complete.")
    return data

def get_mli_config(config):
    """Extracts and sorts MLI layer settings from the config file."""
    if not config['MLI_SETTINGS'].getboolean('enable_mli_separation'):
        return []
    
    layers = []
    for i in range(1, 4):
        start_node = config['MLI_SETTINGS'].getint(f'mli_layer_{i}_start_node', 0)
        if start_node > 0:
            layers.append({'name': f'MLI_Layer_{i}', 'start_node': start_node})
    
    # Sort layers by start_node in descending order to check highest node numbers first
    return sorted(layers, key=lambda x: x['start_node'], reverse=True)

def get_node_layer(node_id, mli_layers):
    """Determines if a node belongs to an MLI layer or the base component."""
    for layer in mli_layers:
        if node_id >= layer['start_node']:
            return layer['name']
    return 'Base'

def create_dataframe_with_layers(parsed_data, mli_layers):
    """
    Converts parsed data into a DataFrame, separating nodes into 'Base' and 'MLI' layers.
    """
    records = []
    for time, decks in parsed_data.items():
        for deck, components in decks.items():
            for component, node_temps in components.items():
                
                # Bucket temperatures by layer ('Base', 'MLI_Layer_1', etc.)
                temps_by_layer = defaultdict(list)
                for node_id, temp in node_temps:
                    layer_name = get_node_layer(node_id, mli_layers)
                    temps_by_layer[layer_name].append(temp)
                
                # Create a record for each layer that has data
                for layer, temps in temps_by_layer.items():
                    if temps:
                        records.append({
                            'Time (s)': time, 'Deck': deck, 'Component': component, 'Layer': layer,
                            'Min_Temp': min(temps), 'Max_Temp': max(temps), 'Avg_Temp': sum(temps) / len(temps),
                        })

    if not records: return None
    df = pd.DataFrame(records)
    df['Time (min)'] = df['Time (s)'] / 60.0
    return df.sort_values(by=['Deck', 'Component', 'Layer', 'Time (min)']).reset_index(drop=True)

# --- PLOTTING FUNCTIONS (with minor adjustments for MLI) ---

def setup_plot(config):
    gs = config['GENERAL_PLOT_SETTINGS']
    plt.rcParams['font.family'] = gs.get('font_family')
    fig, ax = plt.subplots(figsize=(gs.getfloat('figure_width'), gs.getfloat('figure_height')))
    ax.grid(True, which='both', color='lightgray', linestyle='--', linewidth=0.75)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
        spine.set_edgecolor('black')
    return fig, ax

def style_plot(ax, config, title, data_min_temp=None, data_max_temp=None):
    gs = config['GENERAL_PLOT_SETTINGS']
    ax.set_title(title, fontsize=gs.getint('title_fontsize'), fontweight='bold')
    ax.set_xlabel('Time (minutes)', fontsize=gs.getint('label_fontsize'), fontweight='bold')
    ax.set_ylabel('Temperature (°C)', fontsize=gs.getint('label_fontsize'), fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=gs.getint('axis_fontsize'))
    ax.tick_params(axis='x', rotation=90)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(gs.getfloat('x_tick_interval')))
    ax.yaxis.set_major_locator(mticker.MultipleLocator(gs.getfloat('y_tick_interval')))

    y_range_str = gs.get('y_axis_range')
    if y_range_str.lower() != 'auto' and data_min_temp is not None:
        y_min_pref, y_max_pref = map(float, y_range_str.split(','))
        if data_min_temp >= y_min_pref and data_max_temp <= y_max_pref:
            ax.set_ylim(y_min_pref, y_max_pref)

    x_range_str = gs.get('x_axis_range')
    if x_range_str.lower() != 'auto':
        x_min_str, x_max_str = [x.strip() for x in x_range_str.split(',')]
        x_min = float(x_min_str) if x_min_str.lower() != 'auto' else None
        x_max = float(x_max_str) if x_max_str.lower() != 'auto' else None
        ax.set_xlim(left=x_min, right=x_max)

def plot_consolidated(df, deck_name, config, output_dir, zoomed=False):
    """
    Plots all components of a single deck, IGNORING MLI layers.
    """
    fig, ax = setup_plot(config)
    gs = config['GENERAL_PLOT_SETTINGS']
    ts = config['TITLE_SETTINGS']
    colors = cycle(gs.get('color_cycle').replace(' ', '').split(','))
    
    # --- EDITED: Crucially, filter for 'Base' layer only ---
    deck_df = df[(df['Deck'] == deck_name) & (df['Layer'] == 'Base')]
    
    if deck_df.empty:
        print(f"  ⚠️ Skipped consolidated plot for Deck {deck_name}: No 'Base' layer data found.")
        plt.close(fig)
        return

    for component in deck_df['Component'].unique():
        component_df = deck_df[deck_df['Component'] == component]
        ax.plot(component_df['Time (min)'], component_df['Avg_Temp'], 
                label=component, color=next(colors), linewidth=gs.getfloat('line_thickness'))
    
    data_min = deck_df['Avg_Temp'].min()
    data_max = deck_df['Avg_Temp'].max()
    
    if zoomed:
        zs = config['ZOOMED_PLOT_SETTINGS']
        start, end = map(float, zs.get('time_range_minutes').split(','))
        ax.set_xlim(start, end)
        zoomed_df = deck_df[(deck_df['Time (min)'] >= start) & (deck_df['Time (min)'] <= end)]
        if not zoomed_df.empty:
            data_min = zoomed_df['Avg_Temp'].min()
            data_max = zoomed_df['Avg_Temp'].max()
        title_format = ts.get('zoomed_consolidated_title')
        filename = f"Consolidated_{deck_name}_Zoomed"
    else:
        title_format = ts.get('consolidated_title')
        filename = f"Consolidated_{deck_name}"
    
    title = title_format.format(deck=deck_name)
    style_plot(ax, config, title, data_min, data_max)
    
    legend = ax.legend(title='Components', fontsize=gs.getint('legend_fontsize'), loc='upper right')
    legend.get_frame().set_alpha(1.0)
    plt.savefig(os.path.join(output_dir, f"{filename}.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✔️ Saved consolidated plot for Deck {deck_name}" + (" (Zoomed)" if zoomed else ""))

def plot_individual(df, deck, component, layer, config, output_dir, last_two_orbits=False):
    """
    Plots a detailed profile for a single component's specific layer (Base or MLI).
    """
    fig, ax = setup_plot(config)
    gs = config['GENERAL_PLOT_SETTINGS']
    ts = config['TITLE_SETTINGS']
    
    layer_df = df[(df['Deck'] == deck) & (df['Component'] == component) & (df['Layer'] == layer)]
    ax.plot(layer_df['Time (min)'], layer_df['Max_Temp'], label='Max Temp', color='red', linewidth=gs.getfloat('line_thickness'))
    ax.plot(layer_df['Time (min)'], layer_df['Avg_Temp'], label='Avg Temp', color='green', linewidth=gs.getfloat('line_thickness'))
    ax.plot(layer_df['Time (min)'], layer_df['Min_Temp'], label='Min Temp', color='blue', linewidth=gs.getfloat('line_thickness'))
    
    data_min = layer_df['Min_Temp'].min()
    data_max = layer_df['Max_Temp'].max()
    
    filename_suffix = ""
    if last_two_orbits:
        orbit_mins = config['ORBIT'].getfloat('orbit_duration_minutes')
        end_time = layer_df['Time (min)'].max()
        start_time = max(0, end_time - (2 * orbit_mins))
        ax.set_xlim(start_time, end_time)
        
        orbit_df = layer_df[(layer_df['Time (min)'] >= start_time) & (layer_df['Time (min)'] <= end_time)]
        if not orbit_df.empty:
            data_min = orbit_df['Min_Temp'].min()
            data_max = orbit_df['Max_Temp'].max()
        
        title_format = ts.get('last_2_orbit_title')
        filename_suffix = "_Last2Orbits"
    else:
        title_format = ts.get('full_profile_title')

    # Create a clean layer name for titles/filenames (e.g., 'MLI Layer 1')
    clean_layer_name = layer.replace('_', ' ')
    title = title_format.format(component=component.replace('_', ' ').upper(), deck=deck, layer=clean_layer_name)
    style_plot(ax, config, title, data_min, data_max)
    
    legend = ax.legend(fontsize=gs.getint('legend_fontsize'), loc='upper right')
    legend.get_frame().set_alpha(1.0)
    
    # Adjust filename for MLI layers
    layer_filename_part = f"_{layer}" if layer != 'Base' else ""
    filename = f"Profile_{deck}_{component}{layer_filename_part}{filename_suffix}.png"
    plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✔️ Saved profile plot for {deck}_{component} ({layer})" + (" (Last 2 Orbits)" if last_two_orbits else ""))

# --- MAIN EXECUTION ---

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    try:
        config = get_config(script_dir)
        inp = config['INPUT']
        pt = config['PLOT_TYPES']
        fs = config['FOLDER_SETTINGS']
        
        base_output_dir = os.path.join(script_dir, "mli_analysis_output")
        # --- EDITED: Create separate folder paths for Base and MLI plots ---
        folder_paths = {
            'consolidated': os.path.join(base_output_dir, fs.get('consolidated_folder')),
            'zoomed': os.path.join(base_output_dir, fs.get('zoomed_consolidated_folder')),
            'base_full': os.path.join(base_output_dir, fs.get('base_full_profile_folder')),
            'base_orbit': os.path.join(base_output_dir, fs.get('base_last_2_orbit_folder')),
            'mli_full': os.path.join(base_output_dir, fs.get('mli_full_profile_folder')),
            'mli_orbit': os.path.join(base_output_dir, fs.get('mli_last_2_orbit_folder')),
        }
        for path in folder_paths.values():
            os.makedirs(path, exist_ok=True)
        
        # 1. Parse Data
        full_filepath = os.path.join(script_dir, inp.get('input_filename'))
        parsed_data = parse_deck_output_with_nodes(full_filepath)
        if not parsed_data: return
        
        # 2. Create Layered DataFrame
        mli_layers = get_mli_config(config)
        df = create_dataframe_with_layers(parsed_data, mli_layers)
        if df is None:
            print("❌ No data records were created. Cannot generate plots.")
            return
            
        # 3. Generate Plots
        print("\n📈 Generating requested plots...")

        if pt.getboolean('generate_consolidated_deck_plots'):
            for deck in df['Deck'].unique():
                plot_consolidated(df, deck, config, folder_paths['consolidated'], zoomed=False)

        if pt.getboolean('generate_zoomed_consolidated_plots'):
            for deck in df['Deck'].unique():
                plot_consolidated(df, deck, config, folder_paths['zoomed'], zoomed=True)

        # --- EDITED: Loop now separates plots into Base and MLI folders based on the 'Layer' type ---
        if pt.getboolean('generate_full_profile_plots'):
            for _, row in df[['Deck', 'Component', 'Layer']].drop_duplicates().iterrows():
                is_mli = row['Layer'] != 'Base'
                output_folder = folder_paths['mli_full'] if is_mli else folder_paths['base_full']
                plot_individual(df, row['Deck'], row['Component'], row['Layer'], config, output_folder, last_two_orbits=False)

        if pt.getboolean('generate_last_2_orbit_plots'):
            for _, row in df[['Deck', 'Component', 'Layer']].drop_duplicates().iterrows():
                is_mli = row['Layer'] != 'Base'
                output_folder = folder_paths['mli_orbit'] if is_mli else folder_paths['base_orbit']
                plot_individual(df, row['Deck'], row['Component'], row['Layer'], config, output_folder, last_two_orbits=True)

        print("\n🎉 All done! Check the 'mli_analysis_output' folder and its new subdirectories.")

    except Exception as e:
        print(f"\n❌ An error occurred: {e}")

if __name__ == "__main__":
    main()

