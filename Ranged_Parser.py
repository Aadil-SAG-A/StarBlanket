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
    """Reads settings from the new ranged config file."""
    config = configparser.ConfigParser()
    config_path = os.path.join(script_dir, 'ranged_config.ini')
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
                node_temps = temp_pattern.findall(line)
                if node_temps:
                    converted_temps = [(int(node), float(temp)) for node, temp in node_temps]
                    data[current_time][current_deck][current_component].extend(converted_temps)

    print("✅ Parsing complete.")
    return data

def get_mli_config_from_ranges(config):
    """Extracts MLI layer settings based on node ranges from the config file."""
    if not config['MLI_SETTINGS'].getboolean('enable_mli_separation'):
        return []
    
    layers = []
    # Add base layer first
    if config.has_option('MLI_SETTINGS', 'base_layer_node_range'):
        try:
            min_node, max_node = map(int, config['MLI_SETTINGS'].get('base_layer_node_range').split(','))
            layers.append({
                'name': config['MLI_SETTINGS'].get('base_layer_name', 'Base'),
                'min_node': min_node, 'max_node': max_node
            })
        except ValueError:
            print("⚠️ Warning: Could not parse base_layer_node_range. Check format (e.g., 0, 499999).")

    # Add MLI layers
    for i in range(1, 4):
        range_key = f'mli_layer_{i}_node_range'
        if config.has_option('MLI_SETTINGS', range_key):
            try:
                min_node, max_node = map(int, config['MLI_SETTINGS'].get(range_key).split(','))
                layers.append({
                    'name': config['MLI_SETTINGS'].get(f'mli_layer_{i}_name', f'MLI_Layer_{i}'),
                    'min_node': min_node, 'max_node': max_node
                })
            except (ValueError, configparser.NoOptionError):
                print(f"⚠️ Warning: Could not parse {range_key}. Check format (e.g., 500000, 999999).")

    return layers

def get_node_layer(node_id, mli_layers):
    """Determines which layer a node belongs to based on defined ranges."""
    for layer in mli_layers:
        if layer['min_node'] <= node_id <= layer['max_node']:
            return layer['name']
    return 'Unclassified' # Return a default if no range matches

def create_dataframe_with_layers(parsed_data, mli_layers):
    """
    Converts parsed data into a DataFrame, separating nodes based on ranges.
    """
    records = []
    for time, decks in parsed_data.items():
        for deck, components in decks.items():
            for component, node_temps in components.items():
                temps_by_layer = defaultdict(list)
                for node_id, temp in node_temps:
                    layer_name = get_node_layer(node_id, mli_layers)
                    temps_by_layer[layer_name].append(temp)
                
                for layer, temps in temps_by_layer.items():
                    if temps:
                        records.append({
                            'Time (s)': time, 'Deck': deck, 'Component': component, 'Layer': layer,
                            'Min_Temp': min(temps), 'Max_Temp': max(temps), 'Avg_Temp': sum(temps) / len(temps),
                        })

    if not records: return None
    df = pd.DataFrame(records)
    df['Time (min)'] = df['Time (s)'] / 60.0
    
    print("\n--- Data Layer Summary ---")
    print("The following layers were found and processed:")
    print(df.groupby(['Deck', 'Component', 'Layer']).size().reset_index(name='record_counts'))
    print("--------------------------\n")

    return df.sort_values(by=['Deck', 'Component', 'Layer', 'Time (min)']).reset_index(drop=True)

# --- EXCEEDANCE REPORT ---

def generate_exceedance_report(df, config, script_dir):
    """
    Generates a template for thermal limits and creates an exceedance report if the limits are filled in.
    """
    if not config['EXCEEDANCE_REPORT'].getboolean('generate_exceedance_report'):
        return

    print("🔎 Checking for thermal limit exceedances...")
    er_config = config['EXCEEDANCE_REPORT']
    limits_template_path = os.path.join(script_dir, er_config.get('limits_template_filename'))
    exceedance_report_path = os.path.join(script_dir, er_config.get('exceedance_report_filename'))

    # Get unique components and layers from the data
    unique_components = df[['Component', 'Layer']].drop_duplicates().sort_values(by=['Component', 'Layer'])

    if not os.path.exists(limits_template_path):
        print(f"  - Limits template not found. Creating '{limits_template_path}'...")
        template_df = unique_components.copy()
        template_df['min_temp_limit'] = ''
        template_df['max_temp_limit'] = ''
        template_df.to_csv(limits_template_path, index=False)
        print(f"  ✔️ Template created. Please fill in the temperature limits and run this script again.")
        return

    try:
        limits_df = pd.read_csv(limits_template_path)
        limits_df.dropna(subset=['min_temp_limit', 'max_temp_limit'], inplace=True)
        if limits_df.empty:
            print("  - Limits file is empty or contains no valid limits. Skipping exceedance report.")
            return
    except Exception as e:
        print(f"  ❌ Could not read or process the limits file '{limits_template_path}'. Error: {e}")
        return
        
    merged_df = pd.merge(df, limits_df, on=['Component', 'Layer'])

    cold_violations = merged_df[merged_df['Min_Temp'] < merged_df['min_temp_limit']]
    hot_violations = merged_df[merged_df['Max_Temp'] > merged_df['max_temp_limit']]

    if cold_violations.empty and hot_violations.empty:
        print("  ✔️ No temperature limit violations found.")
        pd.DataFrame({'Status': ['No temperature violations found.']}).to_csv(exceedance_report_path, index=False)
        return

    report_records = []
    if not cold_violations.empty:
        cold_idx = cold_violations.loc[cold_violations.groupby(['Component', 'Layer'])['Min_Temp'].idxmin()]
        for _, row in cold_idx.iterrows():
            report_records.append({
                'Component': row['Component'], 'Layer': row['Layer'],
                'Violation_Type': 'Cold', 'Temperature_Reached_C': f"{row['Min_Temp']:.2f}",
                'Limit_C': row['min_temp_limit'], 'Time_min': f"{row['Time (min)']:.2f}"
            })

    if not hot_violations.empty:
        hot_idx = hot_violations.loc[hot_violations.groupby(['Component', 'Layer'])['Max_Temp'].idxmax()]
        for _, row in hot_idx.iterrows():
            report_records.append({
                'Component': row['Component'], 'Layer': row['Layer'],
                'Violation_Type': 'Hot', 'Temperature_Reached_C': f"{row['Max_Temp']:.2f}",
                'Limit_C': row['max_temp_limit'], 'Time_min': f"{row['Time (min)']:.2f}"
            })
            
    report_df = pd.DataFrame(report_records).sort_values(by=['Component', 'Layer'])
    report_df.to_csv(exceedance_report_path, index=False)
    print(f"  ✔️ Exceedance report generated and saved to '{exceedance_report_path}'.")

# --- PLOTTING FUNCTIONS (No changes needed) ---

def setup_plot(config):
    gs = config['GENERAL_PLOT_SETTINGS']
    plt.rcParams['font.family'] = gs.get('font_family')
    fig, ax = plt.subplots(figsize=(gs.getfloat('figure_width'), gs.getfloat('figure_height')))
    ax.grid(True, which='both', color='lightgray', linestyle='--', linewidth=0.75)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
        spine.set_edgecolor('black')
    return fig, ax

def style_plot(ax, config, title, data_min_temp=None, data_max_temp=None, custom_xlim=None):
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

    if custom_xlim:
        ax.set_xlim(custom_xlim)
        start, end = custom_xlim
        ticks = [tick for tick in ax.get_xticks() if tick >= start and tick <= end]
        if len(ticks) > 1:
            ax.set_xticks(ticks)
    else:
        x_range_str = gs.get('x_axis_range', 'auto')
        if x_range_str.lower() != 'auto':
            x_min_str, x_max_str = [x.strip() for x in x_range_str.split(',')]
            x_min = float(x_min_str) if x_min_str.lower() != 'auto' else None
            x_max = float(x_max_str) if x_max_str.lower() != 'auto' else None
            ax.set_xlim(left=x_min, right=x_max)

def plot_consolidated(df, deck_name, config, output_dir, time_range):
    fig, ax = setup_plot(config)
    gs = config['GENERAL_PLOT_SETTINGS']
    ts = config['TITLE_SETTINGS']
    colors = cycle(gs.get('color_cycle').replace(' ', '').split(','))
    
    base_deck_df = df[(df['Deck'] == deck_name) & (df['Layer'] == config['MLI_SETTINGS'].get('base_layer_name', 'Base'))]
    
    start, end = time_range
    plotting_df = base_deck_df[(base_deck_df['Time (min)'] >= start) & (base_deck_df['Time (min)'] <= end)]
    
    if plotting_df.empty:
        print(f"  ⚠️ Skipped consolidated plot for Deck {deck_name}: No data in the time range [{start}, {end}].")
        plt.close(fig)
        return

    for component in plotting_df['Component'].unique():
        component_df = plotting_df[plotting_df['Component'] == component]
        ax.plot(component_df['Time (min)'], component_df['Avg_Temp'], 
                label=component, color=next(colors), linewidth=gs.getfloat('line_thickness'))
    
    data_min = plotting_df['Avg_Temp'].min()
    data_max = plotting_df['Avg_Temp'].max()
    
    if 'zoomed' in output_dir.lower():
        title_format = ts.get('zoomed_consolidated_title')
        filename = f"Consolidated_{deck_name}_Zoomed"
    else:
        title_format = ts.get('consolidated_title')
        filename = f"Consolidated_{deck_name}"
    
    title = title_format.format(deck=deck_name)
    style_plot(ax, config, title, data_min, data_max, custom_xlim=time_range)
    
    legend = ax.legend(title='Components', fontsize=gs.getint('legend_fontsize'), loc='upper right')
    legend.get_frame().set_alpha(1.0)
    plt.savefig(os.path.join(output_dir, f"{filename}.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✔️ Saved consolidated plot for Deck {deck_name} for range [{start}, {end}].")

def plot_individual(df, deck, component, layer, config, output_dir, time_range):
    fig, ax = setup_plot(config)
    gs = config['GENERAL_PLOT_SETTINGS']
    ts = config['TITLE_SETTINGS']
    
    layer_df = df[(df['Deck'] == deck) & (df['Component'] == component) & (df['Layer'] == layer)]
    start, end = time_range
    plotting_df = layer_df[(layer_df['Time (min)'] >= start) & (layer_df['Time (min)'] <= end)]

    if plotting_df.empty:
        print(f"  ⚠️ Skipped individual plot for {deck}_{component}_{layer}: No data in time range [{start}, {end}].")
        plt.close(fig)
        return

    ax.plot(plotting_df['Time (min)'], plotting_df['Max_Temp'], label='Max Temp', color='red', linewidth=gs.getfloat('line_thickness'))
    ax.plot(plotting_df['Time (min)'], plotting_df['Avg_Temp'], label='Avg Temp', color='green', linewidth=gs.getfloat('line_thickness'))
    ax.plot(plotting_df['Time (min)'], plotting_df['Min_Temp'], label='Min Temp', color='blue', linewidth=gs.getfloat('line_thickness'))
    
    data_min = plotting_df['Min_Temp'].min()
    data_max = plotting_df['Max_Temp'].max()
    
    if 'last_days' in output_dir.lower():
        title_format = ts.get('last_days_title')
        filename_suffix = "_LastDays"
    else:
        title_format = ts.get('full_profile_title')
        filename_suffix = ""

    title = title_format.format(component=component.replace('_', ' ').upper(), deck=deck, layer=layer)
    style_plot(ax, config, title, data_min, data_max, custom_xlim=time_range)
    
    legend = ax.legend(fontsize=gs.getint('legend_fontsize'), loc='upper right')
    legend.get_frame().set_alpha(1.0)
    
    layer_filename_part = f"_{layer.replace(' ', '')}" if layer != config['MLI_SETTINGS'].get('base_layer_name', 'Base') else ""
    filename = f"Profile_{deck}_{component}{layer_filename_part}{filename_suffix}.png"
    plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✔️ Saved profile plot for {deck}_{component} ({layer}) for range [{start}, {end}].")

# --- MAIN EXECUTION ---
def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    try:
        config = get_config(script_dir)
        inp = config['INPUT']
        pt = config['PLOT_TYPES']
        fs = config['FOLDER_SETTINGS']
        
        base_output_dir = os.path.join(script_dir, "mli_analysis_output_ranged")
        folder_paths = {k: os.path.join(base_output_dir, v) for k, v in fs.items()}
        for path in folder_paths.values(): os.makedirs(path, exist_ok=True)
        
        full_filepath = os.path.join(script_dir, inp.get('input_filename'))
        parsed_data = parse_deck_output_with_nodes(full_filepath)
        if not parsed_data: return
        
        mli_layers = get_mli_config_from_ranges(config)
        df = create_dataframe_with_layers(parsed_data, mli_layers)
        if df is None:
            print("❌ No data records were created. Cannot generate plots.")
            return

        # --- Generate Summary and Exceedance Reports ---
        if pt.getboolean('generate_summary_report'):
            sr_config = config['SUMMARY_REPORT']
            start, end = map(float, sr_config.get('time_range_minutes').split(','))
            summary_df = df[(df['Time (min)'] >= start) & (df['Time (min)'] <= end)]
            summary_agg = summary_df.groupby(['Component', 'Layer']).agg(
                Overall_Min_Temp=('Min_Temp', 'min'),
                Overall_Max_Temp=('Max_Temp', 'max')
            ).reset_index()
            summary_path = os.path.join(script_dir, sr_config.get('summary_filename'))
            summary_agg.to_csv(summary_path, index=False)
            print(f"📊 Summary report generated and saved to '{summary_path}'.")

        generate_exceedance_report(df, config, script_dir)

        print("\n📈 Generating requested plots...")
        if pt.getboolean('generate_consolidated_deck_plots'):
            time_range = tuple(map(float, pt.get('full_profile_time_range_minutes').split(',')))
            for deck in df['Deck'].unique():
                plot_consolidated(df, deck, config, folder_paths['consolidated_folder'], time_range)

        if pt.getboolean('generate_zoomed_consolidated_plots'):
            time_range = tuple(map(float, pt.get('zoomed_time_range_minutes').split(',')))
            for deck in df['Deck'].unique():
                plot_consolidated(df, deck, config, folder_paths['zoomed_consolidated_folder'], time_range)
        
        if pt.getboolean('generate_full_profile_plots'):
            time_range = tuple(map(float, pt.get('full_profile_time_range_minutes').split(',')))
            for _, row in df[['Deck', 'Component', 'Layer']].drop_duplicates().iterrows():
                folder = folder_paths['mli_full_profile_folder'] if row['Layer'] != config['MLI_SETTINGS'].get('base_layer_name', 'Base') else folder_paths['base_full_profile_folder']
                plot_individual(df, row['Deck'], row['Component'], row['Layer'], config, folder, time_range)

        if pt.getboolean('generate_last_days_plots'):
            time_range = tuple(map(float, pt.get('last_days_time_range_minutes').split(',')))
            for _, row in df[['Deck', 'Component', 'Layer']].drop_duplicates().iterrows():
                folder = folder_paths['mli_last_days_folder'] if row['Layer'] != config['MLI_SETTINGS'].get('base_layer_name', 'Base') else folder_paths['base_last_days_folder']
                plot_individual(df, row['Deck'], row['Component'], row['Layer'], config, folder, time_range)

        print("\n🎉 All done! Check the 'mli_analysis_output_ranged' folder.")
    except Exception as e:
        print(f"\n❌ An error occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
