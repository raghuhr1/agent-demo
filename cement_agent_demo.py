# cement_agent_standalone.py
# Standalone Agentic Streamlit app for two-plant cement manufacturer
# - CSV-backed local DB
# - Rule-based planning and PO drafting
# - Optional local LLM (llama_cpp or gpt4all)
# - No SMTP/email (disabled per request)
#
# Run: pip install streamlit pandas
# Then: streamlit run cement_agent_standalone.py

import streamlit as st
import pandas as pd
import os
import uuid
import threading
import time
from math import ceil
from datetime import datetime, timedelta

# Optional LLM imports will be attempted at runtime if user initializes
LLM_ENGINE = None
LLM_INSTANCE = None

# ---------------- Configuration ----------------
RAW_RECIPE = {
    'Limestone': 1.65,   # tonnes per tonne cement
    'Clay/Shale': 0.40,
    'Gypsum': 0.03,
    'Additives': 0.02,
}

PLANTS = {
    'PlantA': {'capacity_t_per_day': 100, 'start_offset_days': 0},
    'PlantB': {'capacity_t_per_day': 100, 'start_offset_days': 1},
}
TOTAL_CAPACITY_PER_DAY = sum(p['capacity_t_per_day'] for p in PLANTS.values())

PROCUREMENT_PROCESSING_DAYS = 1
PACKING_HANDLING_DAYS = 1
DEFAULT_TRANSPORT_DAYS = 2
SAFETY_DAYS = 7

# ---------------- File paths ----------------
DATA_DIR = 'cement_agent_data'
INVENTORY_CSV = os.path.join(DATA_DIR, 'inventory.csv')
VENDORS_CSV = os.path.join(DATA_DIR, 'vendors.csv')
ORDERS_CSV = os.path.join(DATA_DIR, 'orders.csv')
POS_CSV = os.path.join(DATA_DIR, 'po_drafts.csv')
TRANSPORT_CSV = os.path.join(DATA_DIR, 'transport.csv')
TRUCKS_CSV = os.path.join(DATA_DIR, 'trucks.csv')
AGENT_LOG = os.path.join(DATA_DIR, 'agent_log.csv')

os.makedirs(DATA_DIR, exist_ok=True)

# ---------------- Sample data creation ----------------
def create_sample_files():
    if not os.path.exists(INVENTORY_CSV):
        inv = pd.DataFrame([
            ['RM_LIM', 'Limestone', 'raw', 'tonne', 100, 200, 'QuarryA', '', ''],
            ['RM_CLAY', 'Clay/Shale', 'raw', 'tonne', 100, 50, 'QuarryB', '', ''],
            ['RM_GYP', 'Gypsum', 'raw', 'tonne', 120, 10, 'StoreY', '', ''],
            ['FG_50KG_OPC', 'OPC 50kg Bag', 'finished', 'bag', 0, 300, 'WH1', 'batch-20251101', ''],
        ], columns=['item_id','item_name','material_type','unit','quantity_on_hand','quantity_reserved','location','batch','expiry'])
        inv.to_csv(INVENTORY_CSV, index=False)
    if not os.path.exists(VENDORS_CSV):
        vendors = pd.DataFrame([
            ['V001','QuarryOne','Limestone',3.50,5,2000,'yes','quarryone@example.com'],
            ['V002','ClayCo','Clay/Shale',8.00,7,1000,'no','clayco@example.com'],
            ['V003','GypSupply','Gypsum',120.00,10,200,'no','gypsupply@example.com'],
        ], columns=['vendor_id','vendor_name','material','unit_price','lead_time_days','max_supply_per_week','preferred','vendor_email'])
        vendors.to_csv(VENDORS_CSV, index=False)
    if not os.path.exists(ORDERS_CSV):
        orders = pd.DataFrame([
            ['SO0001','Dealer A','FG_50KG_OPC',200,50,datetime.now().date().isoformat(),(datetime.now().date()+timedelta(days=2)).isoformat(),'new'],
            ['SO0002','Dealer B','FG_50KG_OPC',800,50,datetime.now().date().isoformat(),(datetime.now().date()+timedelta(days=7)).isoformat(),'new'],
        ], columns=['order_id','customer','sku','qty_bags','bag_weight_kg','order_date','desired_delivery_date','status'])
        orders.to_csv(ORDERS_CSV, index=False)
    if not os.path.exists(POS_CSV):
        pd.DataFrame([], columns=['po_id','vendor_id','vendor_name','material','qty','unit_price','required_by','priority','status','created_at','mock_erp_link','sent']).to_csv(POS_CSV, index=False)
    if not os.path.exists(TRANSPORT_CSV):
        pd.DataFrame([], columns=['transport_id','truck_id','order_id','dispatch_date','eta_date','origin','destination','status']).to_csv(TRANSPORT_CSV, index=False)
    if not os.path.exists(TRUCKS_CSV):
        trucks = pd.DataFrame([
            ['T1','Truck 1',25],
            ['T2','Truck 2',25],
            ['T3','Truck 3',18],
        ], columns=['truck_id','description','capacity_t'])
        trucks.to_csv(TRUCKS_CSV, index=False)
    if not os.path.exists(AGENT_LOG):
        pd.DataFrame([], columns=['timestamp','action','details']).to_csv(AGENT_LOG, index=False)

create_sample_files()

# ---------------- Thread-safe I/O ----------------
file_lock = threading.Lock()

def safe_read_csv(path):
    with file_lock:
        return pd.read_csv(path)

def safe_write_csv(df, path):
    with file_lock:
        df.to_csv(path, index=False)
    # Clear cache to ensure fresh data on next load
    clear_cache()

# ---------------- Cached loaders ----------------
@st.cache_data
def load_inventory():
    return safe_read_csv(INVENTORY_CSV)

@st.cache_data
def load_vendors():
    return safe_read_csv(VENDORS_CSV)

@st.cache_data
def load_orders():
    return safe_read_csv(ORDERS_CSV)

@st.cache_data
def load_pos():
    return safe_read_csv(POS_CSV)

@st.cache_data
def load_transports():
    return safe_read_csv(TRANSPORT_CSV)

@st.cache_data
def load_trucks():
    return safe_read_csv(TRUCKS_CSV)

@st.cache_data
def load_agent_log():
    return safe_read_csv(AGENT_LOG)

def clear_cache():
    """Clear Streamlit cache to refresh data after updates."""
    st.cache_data.clear()

def append_agent_log(action, details):
    row = {'timestamp': datetime.now().isoformat(), 'action': action, 'details': str(details)}
    try:
        df = load_agent_log()
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        safe_write_csv(df, AGENT_LOG)
    except Exception:
        # fallback simple append write (CSV like)
        with file_lock:
            with open(AGENT_LOG, 'a', encoding='utf-8') as f:
                f.write(f"{row['timestamp']},{action},{row['details']}\n")

# ---------------- Optional Local LLM ----------------
def try_import_llm_bindings():
    global LLM_ENGINE
    try:
        from llama_cpp import Llama  # type: ignore
        LLM_ENGINE = 'llama_cpp'
        return True
    except Exception:
        try:
            from gpt4all import GPT4All  # type: ignore
            LLM_ENGINE = 'gpt4all'
            return True
        except Exception:
            LLM_ENGINE = None
            return False

def init_local_llm(model_path=None):
    """
    Initialize a local model instance.
    - For llama_cpp: supply model_path (ggml/gguf)
    - For gpt4all: model_path may be a model name or path depending on your install
    Returns (ok_bool, message)
    """
    global LLM_ENGINE, LLM_INSTANCE
    if LLM_ENGINE is None:
        ok = try_import_llm_bindings()
        if not ok:
            return False, "No local LLM bindings found (install llama-cpp-python or gpt4all)."

    try:
        if LLM_ENGINE == 'llama_cpp':
            from llama_cpp import Llama  # type: ignore
            if not model_path:
                return False, "For llama_cpp you must provide a model path to a ggml/gguf model file."
            LLM_INSTANCE = Llama(model_path=model_path)
        elif LLM_ENGINE == 'gpt4all':
            from gpt4all import GPT4All  # type: ignore
            LLM_INSTANCE = GPT4All(model_name=model_path or 'ggml-gpt4all-j')
        append_agent_log('llm_init', f"{LLM_ENGINE} initialized model={model_path}")
        return True, f"LLM initialized ({LLM_ENGINE})"
    except Exception as e:
        return False, f"Failed to init LLM: {e}"

def generate_nl_response(prompt, max_tokens=256):
    if LLM_INSTANCE is None:
        return "Local LLM not initialized. Please initialize a model first."
    try:
        if LLM_ENGINE == 'llama_cpp':
            out = LLM_INSTANCE(prompt=prompt, max_tokens=max_tokens)
            response = out.get('choices', [{}])[0].get('text', '').strip()
            if not response:
                return "[LLM returned empty response]"
            return response
        elif LLM_ENGINE == 'gpt4all':
            response = LLM_INSTANCE.generate(prompt, max_tokens=max_tokens)
            if not response:
                return "[LLM returned empty response]"
            return response
        else:
            return "LLM engine not recognized."
    except Exception as e:
        return f"LLM error: {str(e)}"

# ---------------- Core utilities ----------------
def bags_to_tonnes(qty_bags, bag_weight_kg):
    return qty_bags * bag_weight_kg / 1000.0

def compute_raw_needed_for_tonnes(tonnes):
    return {k: round(v * tonnes, 4) for k, v in RAW_RECIPE.items()}

def get_available_raw(inv_df):
    """
    Return mapping: material name -> usable tonnes (clamped to 0).
    """
    raw = inv_df[inv_df['material_type'] == 'raw']
    mapping = {}
    for _, r in raw.iterrows():
        avail = float(r['quantity_on_hand']) - float(r['quantity_reserved'])
        mapping[r['item_name']] = max(0.0, avail)
    return mapping

def find_vendors_for_material(vendors_df, material):
    """
    Case-insensitive exact match first, then substring fallback.
    """
    mat_lower = str(material).lower()
    if 'material' not in vendors_df.columns:
        return vendors_df.iloc[0:0]
    candidates = vendors_df[vendors_df['material'].str.lower() == mat_lower]
    if candidates.empty:
        candidates = vendors_df[vendors_df['material'].str.lower().str.contains(mat_lower, na=False)]
    if candidates is None:
        return vendors_df.iloc[0:0]
    return candidates.sort_values(by=['preferred','lead_time_days'], ascending=[False, True])

def draft_po(vendor_row, material, qty, priority='normal'):
    po_id = 'PO' + uuid.uuid4().hex[:8].upper()
    created_at = datetime.now().isoformat()
    required_by = (datetime.now().date() + timedelta(days=int(vendor_row['lead_time_days']) + PROCUREMENT_PROCESSING_DAYS)).isoformat()
    mock_erp_link = f"erp.mock/{po_id}"
    return {
        'po_id': po_id,
        'vendor_id': vendor_row['vendor_id'],
        'vendor_name': vendor_row['vendor_name'],
        'material': material,
        'qty': round(qty, 4),
        'unit_price': vendor_row['unit_price'],
        'required_by': required_by,
        'priority': priority,
        'status': 'draft',
        'created_at': created_at,
        'mock_erp_link': mock_erp_link,
        'sent': False,
    }

# ---------------- Planning / Fulfilment ----------------
def plan_fulfilment_for_order(order, inv_df, vendors_df, transport_days=DEFAULT_TRANSPORT_DAYS, assign_transport=False):
    """
    Returns dict:
    {
      order_t, available_finished_t, shortfall_t, raw_needed, raw_shortages,
      earliest_delivery_date, po_drafts, plant_allocations, transport_plan
    }
    """
    results = {}
    available_finished = inv_df[(inv_df['item_id'] == order['sku']) & (inv_df['material_type'] == 'finished')]
    if not available_finished.empty:
        raw_avail = float(available_finished.iloc[0]['quantity_on_hand']) - float(available_finished.iloc[0]['quantity_reserved'])
        finished_bags = max(0.0, raw_avail)
    else:
        finished_bags = 0.0

    order_t = bags_to_tonnes(order['qty_bags'], order['bag_weight_kg'])
    available_finished_t = bags_to_tonnes(finished_bags, order['bag_weight_kg'])
    results['order_t'] = round(order_t,4)
    results['available_finished_t'] = round(available_finished_t,4)

    if available_finished_t >= order_t:
        promise_date = datetime.now().date() + timedelta(days=PACKING_HANDLING_DAYS + transport_days)
        results.update({
            'shortfall_t': 0.0,
            'raw_needed': {},
            'raw_shortages': {},
            'earliest_delivery_date': promise_date.isoformat(),
            'po_drafts': [],
            'plant_allocations': [],
            'transport_plan': []
        })
        return results

    shortfall_t = round(max(0.0, order_t - available_finished_t),4)
    results['shortfall_t'] = shortfall_t
    raw_needed = compute_raw_needed_for_tonnes(shortfall_t)
    results['raw_needed'] = raw_needed

    available_raw = get_available_raw(inv_df)
    raw_shortages = {}
    po_drafts = []
    latest_raw_arrival_date = datetime.now().date()

    for material, qty_needed in raw_needed.items():
        avail = available_raw.get(material, 0.0)
        shortage = round(max(0.0, qty_needed - avail),4)
        raw_shortages[material] = shortage
        if shortage > 0.0:
            candidates = find_vendors_for_material(vendors_df, material)
            if candidates.empty:
                # no vendor found => log and continue
                append_agent_log('vendor_missing', f"No vendor for material {material}")
                continue
            vendor = candidates.iloc[0]
            po = draft_po(vendor, material, shortage, priority='urgent' if (qty_needed / max(0.001, avail)) > 2 else 'normal')
            po_drafts.append(po)
            eta = datetime.now().date() + timedelta(days=int(vendor['lead_time_days']) + PROCUREMENT_PROCESSING_DAYS)
            if eta > latest_raw_arrival_date:
                latest_raw_arrival_date = eta

    results['raw_shortages'] = raw_shortages

    # Multi-plant staggered allocation
    remaining = shortfall_t
    plant_allocations = []
    ordered_plants = sorted(PLANTS.items(), key=lambda x: x[1].get('start_offset_days',0))
    production_end_date = latest_raw_arrival_date
    for pname, pinfo in ordered_plants:
        if remaining <= 0.0:
            break
        daily_cap = pinfo['capacity_t_per_day']
        days_needed = ceil(remaining / daily_cap)
        start_date = max(datetime.now().date() + timedelta(days=pinfo.get('start_offset_days',0)), latest_raw_arrival_date)
        finish_date = start_date + timedelta(days=days_needed)
        produce_qty = min(remaining, days_needed * daily_cap)
        plant_allocations.append({'plant': pname, 'start_date': start_date.isoformat(), 'finish_date': finish_date.isoformat(), 'tonnes': round(produce_qty,3)})
        remaining -= produce_qty
        if finish_date > production_end_date:
            production_end_date = finish_date

    if remaining > 0.0:
        # Put remainder on last plant
        last = ordered_plants[-1]
        pname = last[0]
        pinfo = last[1]
        extra_days = ceil(remaining / pinfo['capacity_t_per_day'])
        start_date = production_end_date
        finish_date = start_date + timedelta(days=extra_days)
        plant_allocations.append({'plant': pname, 'start_date': start_date.isoformat(), 'finish_date': finish_date.isoformat(), 'tonnes': round(remaining,3)})
        production_end_date = finish_date
        remaining = 0.0

    prod_finish_date = production_end_date
    promise_date = prod_finish_date + timedelta(days=PACKING_HANDLING_DAYS + transport_days)
    results['earliest_delivery_date'] = promise_date.isoformat()
    results['po_drafts'] = po_drafts
    results['plant_allocations'] = plant_allocations

    # Optional transport assignment
    transport_plan = []
    if assign_transport:
        trucks_df = load_trucks()
        trucks = trucks_df.to_dict('records')
        remaining_t = order_t
        for t in trucks:
            if remaining_t <= 0.0:
                break
            cap = float(t['capacity_t'])
            use = min(cap, remaining_t)
            dispatch = datetime.now().date() + timedelta(days=1)
            eta = dispatch + timedelta(days=transport_days)
            transport_plan.append({'truck_id': t['truck_id'], 'tonnes': round(use,3), 'dispatch_date': dispatch.isoformat(), 'eta': eta.isoformat()})
            remaining_t -= use
        if remaining_t > 0.0:
            dispatch = datetime.now().date() + timedelta(days=2)
            eta = dispatch + timedelta(days=transport_days)
            transport_plan.append({'truck_id': 'T-ADD', 'tonnes': round(remaining_t,3), 'dispatch_date': dispatch.isoformat(), 'eta': eta.isoformat()})
    results['transport_plan'] = transport_plan
    return results

# ---------------- Agentic loop ----------------
AGENT_STATE = {'running': False, 'iterations': 0}
agent_stop_event = threading.Event()

def agent_perceive():
    return {'inv': load_inventory(), 'vendors': load_vendors(), 'orders': load_orders(), 'pos': load_pos(), 'transports': load_transports()}

def agent_deliberate(state, use_llm=False):
    orders = state['orders']
    inv = state['inv']
    vendors = state['vendors']
    candidates = orders[orders['status'] == 'new'] if not orders.empty else orders
    plan_results = []
    summary_lines = []
    for _, o in candidates.iterrows():
        res = plan_fulfilment_for_order(o, inv, vendors, transport_days=DEFAULT_TRANSPORT_DAYS, assign_transport=False)
        res['order_id'] = o['order_id']
        plan_results.append(res)
        summary_lines.append(f"Order {o['order_id']}: need {res['order_t']}t, shortfall {res['shortfall_t']}t, ETA {res['earliest_delivery_date']}")
    llm_recommendation = None
    if use_llm and LLM_INSTANCE is not None:
        prompt = "You are a production/procurement assistant. Summarize and give up to 3 priority actions:\n"
        prompt += "\n".join(summary_lines) if summary_lines else "No new orders."
        prompt += "\n\nRespond with short bullet points."
        llm_recommendation = generate_nl_response(prompt, max_tokens=200)
        append_agent_log('llm_recommendation', llm_recommendation)
    return {'plan_results': plan_results, 'llm_recommendation': llm_recommendation}

def agent_plan_actions(plan_results):
    po_list = []
    for p in plan_results:
        for po in p.get('po_drafts', []):
            po_list.append(po)
    return {'po_list': po_list}

def agent_execute_actions(actions, auto_save=True):
    if not actions.get('po_list') or len(actions['po_list']) == 0:
        append_agent_log('agent_no_action', 'No PO required this cycle')
        return {'saved':0}
    pos_df = load_pos()
    new_pos = pd.DataFrame(actions['po_list'])
    pos_df = pd.concat([pos_df, new_pos], ignore_index=True)
    if auto_save:
        safe_write_csv(pos_df, POS_CSV)
    append_agent_log('po_saved', f"Saved {len(new_pos)} PO drafts")
    return {'saved': len(new_pos)}

def agent_loop_run(interval_seconds=30, max_iterations=0, use_llm=False):
    AGENT_STATE['running'] = True
    AGENT_STATE['iterations'] = 0
    append_agent_log('agent_start', f"Start loop every {interval_seconds}s; use_llm={use_llm}")
    while not agent_stop_event.is_set():
        if max_iterations and AGENT_STATE['iterations'] >= max_iterations:
            append_agent_log('agent_complete', f"Reached max_iterations {max_iterations}")
            break
        try:
            state = agent_perceive()
            deliberation = agent_deliberate(state, use_llm=use_llm)
            plan_results = deliberation['plan_results']
            actions = agent_plan_actions(plan_results)
            res = agent_execute_actions(actions, auto_save=True)
            AGENT_STATE['iterations'] += 1
            append_agent_log('agent_cycle', f"Iter {AGENT_STATE['iterations']} - saved {res['saved']} POs")
        except Exception as e:
            append_agent_log('agent_error', str(e))
        # sleep with early exit
        for _ in range(int(interval_seconds)):
            if agent_stop_event.is_set():
                break
            time.sleep(1)
    AGENT_STATE['running'] = False
    append_agent_log('agent_stop', 'Agent loop stopped')

# ---------------- Streamlit UI ----------------
st.set_page_config(page_title='CementOps Agent (Standalone)', layout='wide')
st.title('CementOps — Standalone Agent ')

# Load current data for display
inv_df = load_inventory()
vendors_df = load_vendors()
orders_df = load_orders()
pos_df = load_pos()
trucks_df = load_trucks()
agent_log_df = load_agent_log()

# Sidebar controls
st.sidebar.header('Agent Controls')
interval = st.sidebar.number_input('Agent interval (sec)', value=30, min_value=5)
max_iters = st.sidebar.number_input('Max iterations (0=unlimited)', value=0, min_value=0)
use_llm_for_agent = st.sidebar.checkbox('Use local LLM for agent deliberation', value=False)

st.sidebar.markdown('Local LLM (optional)')
st.sidebar.write('If you have a local model and bindings (llama_cpp or gpt4all), provide model path/name and Initialize.')
model_path = st.sidebar.text_input('Local LLM model path/name (optional)', value='')
if st.sidebar.button('Initialize local LLM'):
    ok, msg = init_local_llm(model_path or None)
    if ok:
        st.sidebar.success(msg)
    else:
        st.sidebar.error(msg)

if 'agent_thread' not in st.session_state:
    st.session_state['agent_thread'] = None

col1, col2 = st.sidebar.columns(2)
if col1.button('Start Agent'):
    if st.session_state['agent_thread'] and st.session_state['agent_thread'].is_alive():
        st.sidebar.warning('Agent already running')
    else:
        agent_stop_event.clear()
        t = threading.Thread(target=agent_loop_run, args=(interval, max_iters, use_llm_for_agent), daemon=True)
        st.session_state['agent_thread'] = t
        t.start()
        st.sidebar.success('Agent started')

if col2.button('Stop Agent'):
    agent_stop_event.set()
    st.sidebar.info('Stop signal sent; agent will stop after current cycle')

# Main Tabs
tabs = st.tabs(['Dashboard','Inventory','Orders','Procurement (POs)','Transport','Agent Log','LLM Playground','Settings','Data Upload'])

with tabs[0]:
    st.header('Dashboard')
    col1, col2, col3, col4 = st.columns(4)
    raw_map = get_available_raw(inv_df)
    def days_cov(mat):
        per_t = RAW_RECIPE.get(mat, sum(RAW_RECIPE.values())/len(RAW_RECIPE))
        consumption_per_day = per_t * TOTAL_CAPACITY_PER_DAY
        return round(raw_map.get(mat,0.0)/consumption_per_day, 2) if consumption_per_day>0 else float('inf')
    col1.metric('Limestone days coverage', days_cov('Limestone'))
    col2.metric('Clay/Shale days coverage', days_cov('Clay/Shale'))
    col3.metric('Gypsum days coverage', days_cov('Gypsum'))
    col4.metric('Plant capacity/day (t)', TOTAL_CAPACITY_PER_DAY)
    st.markdown('---')
    if st.button('Run planning for NEW orders once'):
        state = agent_perceive()
        deliberation = agent_deliberate(state, use_llm=use_llm_for_agent)
        plan_results = deliberation['plan_results']
        actions = agent_plan_actions(plan_results)
        res = agent_execute_actions(actions, auto_save=True)
        st.success(f"Saved {res['saved']} PO(s).")
        if deliberation.get('llm_recommendation'):
            st.subheader('LLM recommendation')
            st.write(deliberation['llm_recommendation'])

with tabs[1]:
    st.header('Inventory')
    st.dataframe(inv_df)

with tabs[2]:
    st.header('Orders')
    st.dataframe(orders_df)
    st.markdown('---')
    if not orders_df.empty:
        sel = st.selectbox('Select order to plan', orders_df['order_id'].tolist())
        if st.button('Compute plan for selected order'):
            o = orders_df[orders_df['order_id'] == sel].iloc[0]
            res = plan_fulfilment_for_order(o, load_inventory(), load_vendors(), assign_transport=False)
            st.json(res)

with tabs[3]:
    st.header('Procurement (PO drafts)')
    pos_table = load_pos()
    st.dataframe(pos_table)
    st.markdown('You can review PO drafts in the CSV. (Emailing removed.)')

with tabs[4]:
    st.header('Transport')
    st.subheader('Available trucks')
    st.dataframe(trucks_df)
    st.subheader('Transport plans')
    transports = load_transports()
    st.dataframe(transports)
    st.markdown('Transport scheduling is simple: assign trucks to orders in the CSV file.')

with tabs[5]:
    st.header('Agent Log')
    log = load_agent_log()
    st.dataframe(log.tail(200))
    if st.button('Clear agent log'):
        pd.DataFrame([], columns=['timestamp','action','details']).to_csv(AGENT_LOG, index=False)
        st.success('Agent log cleared')

with tabs[6]:
    st.header('LLM Playground')
    st.write('If you initialized a local model, try prompts here.')
    prompt = st.text_area('Prompt', value='Summarize current shortages and recommend 3 actions.')
    if st.button('Run prompt'):
        out = generate_nl_response(prompt, max_tokens=300)
        st.text_area('LLM output', value=out, height=200)

with tabs[7]:
    st.header('Settings & About')
    st.markdown('''\
- This app drafts POs (saved to `cement_agent_data/po_drafts.csv`).\
- SMTP/email functionality was intentionally removed.\
- Local LLM support is optional: install `llama-cpp-python` or `gpt4all` and supply a model path/name.\
- For production use: replace CSV with a proper DB, secure credentials, and add vendor APIs.\
''')

with tabs[8]:
    st.header("Upload CSV Data Files")

    st.markdown("""
    Use this panel to upload updated CSV files without modifying the main script.
    Files you can upload:
    - **inventory.csv**
    - **vendors.csv**
    - **orders.csv**
    - **po_drafts.csv**
    - **transport.csv**
    - **trucks.csv**
    """)

    csv_map = {
        "Inventory": INVENTORY_CSV,
        "Vendors": VENDORS_CSV,
        "Orders": ORDERS_CSV,
        "PO Drafts": POS_CSV,
        "Transport": TRANSPORT_CSV,
        "Trucks": TRUCKS_CSV
    }

    selected = st.selectbox("Choose file to update", list(csv_map.keys()))
    uploaded = st.file_uploader(f"Upload new {selected} CSV", type=['csv'])

    if uploaded is not None:
        df_new = pd.read_csv(uploaded)
        safe_write_csv(df_new, csv_map[selected])
        st.success(f"{selected} CSV updated successfully!")
        st.dataframe(df_new)
        st.info("Cache cleared - data will refresh on next interaction.")
