import pandas as pd
import numpy as np
import json
import os
import logging
from datetime import datetime, timedelta, time
from quant_data_lib.Quant_data_lib import get_indices_data, get_options_data, get_OptContract

def setup_logger(log_dir):
    """Sets up the logger to save logs to a file."""
    log_path = os.path.join(log_dir, 'backtest.log')
    
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    # Remove existing handlers to avoid duplicate logs
    if logger.hasHandlers():
        logger.handlers.clear()
        
    # Create file handler
    fh = logging.FileHandler(log_path)
    fh.setLevel(logging.INFO)
    
    # Create formatter and add it to the handler
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    
    # Add the handler to the logger
    logger.addHandler(fh)
    
    return logger

def generate_report(results_df, config, output_dir):
    """Generates a performance report from backtest results and saves it as a JSON file."""
    
    report_path = os.path.join(output_dir, 'report.json')

    # --- Basic Metrics ---
    total_trades = len(results_df)
    if total_trades == 0:
        logging.warning("No trades were made. Cannot generate a report.")
        return

    profitable_trades = len(results_df[results_df['pnl'] > 0])
    win_rate = (profitable_trades / total_trades) * 100 if total_trades > 0 else 0
    
    # --- PnL and Charges ---
    total_pnl_gross = results_df['pnl'].sum()
    
    trade_charge = 50  # As per requirement
    total_charges = total_trades * trade_charge
    total_pat = total_pnl_gross - total_charges
    results_df['pat'] = results_df['pnl'] - trade_charge
    
    # --- Capital and Returns ---
    initial_capital = config['strategy']['risk_management'].get('initial_capital', 0)
    return_on_initial_capital_gross_pct = (total_pnl_gross / initial_capital) * 100 if initial_capital > 0 else 0
    return_on_initial_capital_pat_pct = (total_pat / initial_capital) * 100 if initial_capital > 0 else 0
    
    # --- Max Drawdown Calculation ---
    # Ensure exit_timestamp is timezone-naive before sorting
    results_df['exit_timestamp'] = pd.to_datetime(results_df['exit_timestamp']).dt.tz_localize(None)
    pnl_over_time = results_df.sort_values('exit_timestamp')['pnl'].cumsum()
    cumulative_pnl = initial_capital + pnl_over_time
    peak = cumulative_pnl.cummax()
    drawdown = peak - cumulative_pnl
    max_drawdown = drawdown.max()
    max_drawdown_pct = (max_drawdown / initial_capital) * 100 if initial_capital > 0 else 0

    # --- Sharpe Ratio Calculation ---
    daily_pnl = results_df.set_index('exit_timestamp')['pat'].resample('D').sum()
    daily_returns = daily_pnl / initial_capital if initial_capital > 0 else pd.Series([0])
    
    if len(daily_returns) > 1 and daily_returns.std() != 0:
        # Assuming 252 trading days in a year for annualization
        sharpe_ratio = (daily_returns.mean() / daily_returns.std()) * np.sqrt(252)
    else:
        sharpe_ratio = 0

    # --- Assemble Report ---
    report = {
        "total_trades": total_trades,
        "profitable_trades": profitable_trades,
        "win_rate": round(win_rate, 2),
        "total_pnl_gross": round(total_pnl_gross, 2),
        "total_charges": round(total_charges, 2),
        "total_pat": round(total_pat, 2),
        "initial_capital": initial_capital,
        "return_on_initial_capital_gross_pct": round(return_on_initial_capital_gross_pct, 2),
        "return_on_initial_capital_pat_pct": round(return_on_initial_capital_pat_pct, 2),
        "max_drawdown": round(max_drawdown, 3),
        "max_drawdown_pct": round(max_drawdown_pct, 4),
        "sharpe_ratio": round(sharpe_ratio, 3)
    }
    
    # --- Save Report ---
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=4)
        
    logging.info(f"Performance report saved to {report_path}")

    # --- Generate Equity and Drawdown Plot ---
    try:
        import plotly.graph_objs as go
        from plotly.subplots import make_subplots

        # Prepare data for plotting
        daily_pnl = results_df.set_index('exit_timestamp')['pnl'].resample('D').sum()
        drawdown_plot = drawdown

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08)

        # Daily PnL Curve (as bars)
        fig.add_trace(
            go.Bar(
                x=daily_pnl.index,
                y=daily_pnl.values,
                name='Daily PnL',
                marker_color=['green' if v >= 0 else 'red' for v in daily_pnl.values]
            ),
            row=1,
            col=1
        )

        # Drawdown Curve
        fig.add_trace(
            go.Scatter(
                x=drawdown_plot.index,
                y=drawdown_plot.values,
                name='Drawdown',
                line=dict(color='red'),
                fill='tozeroy'
            ),
            row=2,
            col=1
        )

        fig.update_yaxes(title_text='Daily PnL', row=1, col=1)
        fig.update_yaxes(title_text='Drawdown', row=2, col=1, zeroline=True, zerolinewidth=1)
        fig.update_xaxes(title_text='Time', row=2, col=1)

        fig.update_layout(title='Daily PnL and Drawdown', hovermode='x unified', showlegend=True, height=700)

        html_path = os.path.join(output_dir, 'equity_drawdown.html')
        # fig.write_html(str(html_path), include_plotlyjs='cdn')
        logging.info(f"Equity/drawdown plot saved to {html_path}")
    except Exception as e:
        logging.warning(f"Plotly not available or failed to generate plot: {e}")

def load_config(config_path='config.json'):
    with open(config_path, 'r') as f:
        return json.load(f)

def calculate_strike_price(price, offset, strike_interval, round_up=False):
    adjusted_price = price + offset
    if round_up and offset > 0:
        return int(np.ceil(adjusted_price / strike_interval)) * strike_interval
    else:
        return int(np.floor(adjusted_price / strike_interval)) * strike_interval

def get_strike_prices(spot_price, config):
    strikes = config['strategy']['strikes']
    
    put_strike = calculate_strike_price(spot_price, strikes['put_offset'], strikes['strike_interval'])
    call_strike = calculate_strike_price(spot_price, strikes['call_offset'], strikes['strike_interval'], round_up=True)
    
    hedge_put_strike = put_strike - strikes['hedge_offset']
    hedge_call_strike = call_strike + strikes['hedge_offset']
    
    return {
        'put_strike': put_strike,
        'call_strike': call_strike,
        'hedge_put_strike': hedge_put_strike,
        'hedge_call_strike': hedge_call_strike
    }

class PositionTracker:
    def __init__(self):
        self.positions = []
        self.put_sl_count = 0
        self.call_sl_count = 0
        self.total_put_short = 0
        self.total_call_short = 0
        self.total_put_long = 0
        self.total_call_long = 0
        
    def add_position(self, timestamp, position_type, strike, contract, price, lot_size, expiry_type):
        position = {
            'timestamp': timestamp,
            'type': position_type,
            'strike': strike,
            'contract': contract,
            'entry_price': price,
            'max_price': price,
            'lot_size': lot_size,
            'expiry_type': expiry_type,
            'status': 'open',
            'exit_price': None,
            'exit_timestamp': None,
            'pnl': 0
        }
        self.positions.append(position)
        
        if position_type == 'short_put':
            self.total_put_short += lot_size
        elif position_type == 'short_call':
            self.total_call_short += lot_size
        elif position_type == 'long_put':
            self.total_put_long += lot_size
        elif position_type == 'long_call':
            self.total_call_long += lot_size
            
    def check_stop_loss(self, current_prices, sl_percentage, current_time):
        triggered = []
        for pos in self.positions:
            if pos['status'] == 'open' and pos['type'] in ['short_put', 'short_call']:
                if pos['contract'] in current_prices:
                    current_price = current_prices[pos['contract']]
                    sl_price = pos['entry_price'] * (1 + sl_percentage / 100)
                    
                    if current_price >= sl_price:
                        pos['status'] = 'closed_sl'
                        pos['exit_price'] = current_price
                        pos['exit_timestamp'] = current_time
                        pos['pnl'] = (pos['entry_price'] - current_price) * pos['lot_size']
                        triggered.append(pos)
                        
                        if pos['type'] == 'short_put':
                            self.put_sl_count += pos['lot_size']
                            self.total_put_short -= pos['lot_size']
                        elif pos['type'] == 'short_call':
                            self.call_sl_count += pos['lot_size']
                            self.total_call_short -= pos['lot_size']
        
        return triggered
    
    def exit_positions(self, current_prices, exit_count, position_type, current_time):
        exited = 0
        for pos in self.positions:
            if (pos['status'] == 'open' and pos['type'] == position_type and 
                pos['contract'] in current_prices and exited < exit_count):
                
                pos['status'] = 'closed_exit'
                pos['exit_price'] = current_prices[pos['contract']]
                pos['exit_timestamp'] = current_time
                pos['pnl'] = (pos['entry_price'] - pos['exit_price']) * pos['lot_size']
                exited += 1
                
                if position_type == 'short_put':
                    self.total_put_short -= pos['lot_size']
                elif position_type == 'short_call':
                    self.total_call_short -= pos['lot_size']
        
        return exited
    
    def exit_monthly_positions(self, current_prices, current_time, contract_expiries):
        for pos in self.positions:
            if (pos['status'] == 'open' and pos['expiry_type'] == 'monthly' and
                pos['contract'] in current_prices and pos['contract'] in contract_expiries):
                
                contract_expiry_date = contract_expiries[pos['contract']].date()
                current_date = current_time.date()
                
                if (contract_expiry_date == current_date and current_time.time() >= time(15, 10)):
                    pos['status'] = 'closed_expiry'
                    pos['exit_price'] = current_prices[pos['contract']]
                    pos['exit_timestamp'] = current_time
                    pos['pnl'] = (pos['entry_price'] - pos['exit_price']) * pos['lot_size']
                    
                    # Update long position counts when closing
                    if pos['type'] == 'long_put':
                        self.total_put_long -= pos['lot_size']
                        logging.info(f"{current_time} - Long PUT expired | Contract: {pos['contract'][:20]}... | Total Put Long: {self.total_put_long}")
                    elif pos['type'] == 'long_call':
                        self.total_call_long -= pos['lot_size']
                        logging.info(f"{current_time} - Long CALL expired | Contract: {pos['contract'][:20]}... | Total Call Long: {self.total_call_long}")
    
    def exit_all_positions_on_last_day(self, current_prices, current_time, is_last_day):
        """Close all open positions at 15:29 on the last day of backtest and mark them as marked_to_market"""
        if not is_last_day or current_time.time() < time(15, 29):
            return
            
        for pos in self.positions:
            if pos['status'] == 'open' and pos['contract'] in current_prices:
                pos['status'] = 'marked_to_market'
                pos['exit_price'] = current_prices[pos['contract']]
                pos['exit_timestamp'] = current_time
                
                # Calculate PnL based on position type
                if pos['type'] in ['short_put', 'short_call']:
                    # For short positions: profit when price goes down
                    pos['pnl'] = (pos['entry_price'] - pos['exit_price']) * pos['lot_size']
                else:  # long_put, long_call
                    # For long positions: profit when price goes up
                    pos['pnl'] = (pos['exit_price'] - pos['entry_price']) * pos['lot_size']
                
                # Update position counts when closing
                if pos['type'] == 'long_put':
                    self.total_put_long -= pos['lot_size']
                elif pos['type'] == 'long_call':
                    self.total_call_long -= pos['lot_size']

def should_enter_trade(current_time, config):
    entry_config = config['strategy']['entry_times']
    start_time = datetime.strptime(entry_config['start'], '%H:%M').time()
    last_entry_time = datetime.strptime(entry_config['last_entry'], '%H:%M').time()
    
    current_time_only = current_time.time()
    
    if current_time_only < start_time or current_time_only > last_entry_time:
        return False
    
    minutes_since_start = (current_time_only.hour - start_time.hour) * 60 + (current_time_only.minute - start_time.minute)
    return minutes_since_start % entry_config['interval_minutes'] == 0

def should_exit_trade(current_time, config):
    exit_config = config['strategy']['exit_times']
    start_time = datetime.strptime(exit_config['start'], '%H:%M').time()
    
    current_time_only = current_time.time()
    
    if current_time_only < start_time:
        return False
    
    minutes_since_start = (current_time_only.hour - start_time.hour) * 60 + (current_time_only.minute - start_time.minute)
    should_exit = minutes_since_start % exit_config['interval_minutes'] == 0
    
    if should_exit:
        logging.info(f"Exit signal at {current_time_only}")
    
    return should_exit

def get_contract_name(underlying, strike, option_type, expiry_date):
    expiry_str = expiry_date.strftime('%d%b%y').upper()
    return f"{underlying}{expiry_str}{int(strike)}{option_type}"

def get_current_monthly_expiry(contracts_df, current_date, last_monthly_expiry):
    """Get current monthly expiry. Selects the last expiry of the current month and keeps it until it passes."""
    
    # If we have a last monthly expiry and it hasn't passed yet, keep using it
    if last_monthly_expiry and current_date <= last_monthly_expiry.date():
        return last_monthly_expiry
    
    # Find all expiries
    all_expiries = contracts_df['expiry'].drop_duplicates().sort_values()
    
    # Get expiries that are > current_date (expiry has passed, need next month)
    future_expiries = all_expiries[all_expiries.dt.date > current_date]
    
    if future_expiries.empty:
        return None
    
    # Get current month and year (or next month if current expiry passed)
    current_year = current_date.year
    current_month = current_date.month
    
    # Find all expiries in the current/next month
    month_expiries = future_expiries[
        (future_expiries.dt.year == current_year) & 
        (future_expiries.dt.month == current_month)
    ]
    
    # If no expiries in current month, move to next month
    if month_expiries.empty:
        # Find the next available month
        next_expiry = future_expiries.iloc[0]
        next_year = next_expiry.year
        next_month = next_expiry.month
        
        month_expiries = future_expiries[
            (future_expiries.dt.year == next_year) & 
            (future_expiries.dt.month == next_month)
        ]
    # Return the last (biggest) expiry of that month
    if not month_expiries.empty:
        return month_expiries.iloc[-1]
    
    return None

def run_backtest():
    # The config path is now relative to the strategy directory
    config_path = 'config.json'
    config = load_config(config_path)
    
    # --- Create Report Directory & Setup Logger ---
    run_timestamp = datetime.now().strftime('%Y-%m-%d_%H%M%S')
    # Output dir is inside the strategy folder
    output_dir = os.path.join('report', run_timestamp)
    os.makedirs(output_dir, exist_ok=True)
    logger = setup_logger(output_dir)
    
    # Get dates from environment variables if available, otherwise from config
    start_date_str = os.environ.get('BACKTEST_START_DATE', config['backtest']['start_date'])
    end_date_str = os.environ.get('BACKTEST_END_DATE', config['backtest']['end_date'])
    
    start_date = datetime.strptime(start_date_str, '%Y-%m-%d')
    end_date = datetime.strptime(end_date_str, '%Y-%m-%d')
    
    max_inventory = config['strategy']['risk_management']['max_inventory']
    
    index_data = get_indices_data(
        start_date=start_date,
        end_date=end_date,
        symbols=[config['strategy']['instruments']['index_symbol']]
    )
    
    contracts_info = get_OptContract(
        start_date=start_date,
        end_date=end_date,
        symbols=[config['strategy']['instruments']['index']],
        query_type="get_Contracts_info"
    )
    
    if 'expirydate' in contracts_info.columns:
        contracts_info = contracts_info.rename(columns={'expirydate': 'expiry', 'optiontype': 'option_type'})
    contracts_info['expiry'] = pd.to_datetime(contracts_info['expiry'])
    
    if 'datetime' not in index_data.columns:
        cols = index_data.columns.str.lower()
        date_col = next((c for c in index_data.columns if 'date' in c.lower()), None)
        time_col = next((c for c in index_data.columns if 'time' in c.lower() and 'date' not in c.lower()), None)

        if date_col and time_col:
            index_data['datetime'] = pd.to_datetime(index_data[date_col].astype(str) + ' ' + index_data[time_col].astype(str), errors='coerce')
        else:
            raise ValueError("No valid date/time columns found in index_data.")

    
    index_data = index_data.sort_values('datetime').reset_index(drop=True)
    
    # Filter to market hours (9:15 AM to 3:30 PM)
    index_data['time'] = index_data['datetime'].dt.time
    market_start = time(9, 15)
    market_end = time(15, 30)
    index_data = index_data[
        (index_data['time'] >= market_start) & 
        (index_data['time'] <= market_end)
    ].reset_index(drop=True)
    logging.info(f"Filtered to market hours: {len(index_data)} rows")
    
    tracker = PositionTracker()
    all_contracts = set()
    last_monthly_expiry = None
    
    # Fetch all options data once at the beginning
    logging.info("Fetching all possible options data...")
    all_options_data = get_options_data(
        start_date=start_date,
        end_date=end_date,
        contracts=contracts_info['contracts'].tolist()
    )
    if 'datetime' not in all_options_data.columns:
        if 'Date' in all_options_data.columns and 'Time' in all_options_data.columns:
            all_options_data['datetime'] = pd.to_datetime(all_options_data['Date'].astype(str) + ' ' + all_options_data['Time'].astype(str), errors='coerce')
        elif 'date' in all_options_data.columns and 'time' in all_options_data.columns:
            all_options_data['datetime'] = pd.to_datetime(all_options_data['date'].astype(str) + ' ' + all_options_data['time'].astype(str), errors='coerce')
    if 'Contract' in all_options_data.columns:
        all_options_data = all_options_data.rename(columns={'Contract': 'contracts'})
    elif 'contract' in all_options_data.columns:
        all_options_data = all_options_data.rename(columns={'contract': 'contracts'})
    all_options_data = all_options_data.sort_values('datetime').reset_index(drop=True)
    close_col = 'Close' if 'Close' in all_options_data.columns else 'close'
    logging.info("Finished fetching all options data.")

    close_col_index = 'Close' if 'Close' in index_data.columns else 'close'
    
    for idx, row in index_data.iterrows():
        current_time = row['datetime']
        spot_price = row[close_col_index]
        current_date = current_time.date()
        is_last_day = (current_date == end_date.date())

        # --- 1. Get current prices for all known contracts ---
        current_prices = {}
        for contract in all_contracts:
            price_match = all_options_data[
                (all_options_data['contracts'] == contract) &
                (all_options_data['datetime'] <= current_time)
            ].tail(1)
            if not price_match.empty:
                current_prices[contract] = price_match[close_col].iloc[0]

        # --- 2. Set entry prices for any new positions ---
        for pos in tracker.positions:
            if pos['entry_price'] == 0 and pos['contract'] in current_prices:
                pos['entry_price'] = current_prices[pos['contract']]
                logging.info(f"Set entry price for {pos['contract']} at {pos['timestamp']}: {pos['entry_price']}")

        # --- 3. Check for stop-loss triggers ---
        if current_prices:
            sl_percentage = config['strategy']['risk_management']['stop_loss_percentage']
            for pos in tracker.positions:
                if (pos['status'] == 'open' and pos['type'] in ['short_put', 'short_call'] and
                        pos['contract'] in current_prices and pos['entry_price'] > 0 and
                        current_time > pos['timestamp']):
                    
                    current_price = current_prices[pos['contract']]
                    if pos.get('max_price', 0) < current_price:
                        pos['max_price'] = current_price
                    sl_price = pos['entry_price'] * (1 + sl_percentage / 100)
                    
                    if current_price >= sl_price:
                        pos['status'] = 'closed_sl'
                        pos['exit_price'] = current_price
                        pos['exit_timestamp'] = current_time
                        pos['pnl'] = (pos['entry_price'] - current_price) * pos['lot_size']
                        
                        if pos['type'] == 'short_put':
                            tracker.put_sl_count += pos['lot_size']
                            tracker.total_put_short -= pos['lot_size']
                            logging.info(f"{current_time} - PUT SL triggered | Contract: {pos['contract'][:20]}... | Put SL Count: {tracker.put_sl_count}, Total Put Short: {tracker.total_put_short}")
                        elif pos['type'] == 'short_call':
                            tracker.call_sl_count += pos['lot_size']
                            tracker.total_call_short -= pos['lot_size']
                            logging.info(f"{current_time} - CALL SL triggered | Contract: {pos['contract'][:20]}... | Call SL Count: {tracker.call_sl_count}, Total Call Short: {tracker.total_call_short}")

        # --- 4. Check for trade entry conditions ---
        if should_enter_trade(current_time, config):
            lot_size = config['strategy']['risk_management']['lot_size']
            
            # Get expiries and strikes for new potential trades
            available_expiries = contracts_info[contracts_info['expiry'].dt.date >= current_date]['expiry']
            if not available_expiries.empty:
                current_expiry = available_expiries.min()
                monthly_expiry = get_current_monthly_expiry(contracts_info, current_date, last_monthly_expiry)
                if monthly_expiry:
                    last_monthly_expiry = monthly_expiry
                
                strikes = get_strike_prices(spot_price, config)

                # --- Enter Short Put ---
                if tracker.total_put_short < max_inventory:
                    put_match = contracts_info[
                        (contracts_info['expiry'] == current_expiry) &
                        (contracts_info['strike'] == strikes['put_strike']) &
                        (contracts_info['option_type'] == 'PE')
                    ]
                    if not put_match.empty:
                        put_contract = put_match['contracts'].iloc[0]
                        all_contracts.add(put_contract)
                        tracker.add_position(current_time, 'short_put', strikes['put_strike'], put_contract, 0, lot_size, 'weekly')
                        logging.info(f"{current_time} - Added SHORT PUT | Total Shorts: {tracker.total_put_short}")
                
                # --- Enter Long Put (Hedge) ---
                net_put_short = tracker.total_put_short - tracker.put_sl_count
                if tracker.total_put_long < net_put_short and tracker.total_put_long < max_inventory:
                    hedge_put_match = contracts_info[
                        (contracts_info['expiry'] == monthly_expiry) &
                        (contracts_info['strike'] == strikes['hedge_put_strike']) &
                        (contracts_info['option_type'] == 'PE')
                    ]
                    if not hedge_put_match.empty:
                        hedge_put_contract = hedge_put_match['contracts'].iloc[0]
                        all_contracts.add(hedge_put_contract)
                        tracker.add_position(current_time, 'long_put', strikes['hedge_put_strike'], hedge_put_contract, 0, lot_size, 'monthly')
                        logging.info(f"{current_time} - Added LONG PUT hedge | Net Shorts: {net_put_short}, Total Longs: {tracker.total_put_long}")

                # --- Enter Short Call ---
                if tracker.total_call_short < max_inventory:
                    call_match = contracts_info[
                        (contracts_info['expiry'] == current_expiry) &
                        (contracts_info['strike'] == strikes['call_strike']) &
                        (contracts_info['option_type'] == 'CE')
                    ]
                    if not call_match.empty:
                        call_contract = call_match['contracts'].iloc[0]
                        all_contracts.add(call_contract)
                        tracker.add_position(current_time, 'short_call', strikes['call_strike'], call_contract, 0, lot_size, 'weekly')
                        logging.info(f"{current_time} - Added SHORT CALL | Total Shorts: {tracker.total_call_short}")

                # --- Enter Long Call (Hedge) ---
                net_call_short = tracker.total_call_short - tracker.call_sl_count
                if tracker.total_call_long < net_call_short and tracker.total_call_long < max_inventory:
                    hedge_call_match = contracts_info[
                        (contracts_info['expiry'] == monthly_expiry) &
                        (contracts_info['strike'] == strikes['hedge_call_strike']) &
                        (contracts_info['option_type'] == 'CE')
                    ]
                    if not hedge_call_match.empty:
                        hedge_call_contract = hedge_call_match['contracts'].iloc[0]
                        all_contracts.add(hedge_call_contract)
                        tracker.add_position(current_time, 'long_call', strikes['hedge_call_strike'], hedge_call_contract, 0, lot_size, 'monthly')
                        logging.info(f"{current_time} - Added LONG CALL hedge | Net Shorts: {net_call_short}, Total Longs: {tracker.total_call_long}")

        # --- 5. Check for trade exits ---
        if current_prices:
            contract_expiries = {}
            for contract in all_contracts:
                expiry_match = contracts_info[contracts_info['contracts'] == contract]
                if not expiry_match.empty:
                    contract_expiries[contract] = expiry_match['expiry'].iloc[0]
            
            tracker.exit_monthly_positions(current_prices, current_time, contract_expiries)
            tracker.exit_all_positions_on_last_day(current_prices, current_time, is_last_day)
            
            if should_exit_trade(current_time, config):
                lot_size = config['strategy']['risk_management']['lot_size']
                puts_exited = tracker.exit_positions(current_prices, lot_size, 'short_put', current_time)
                calls_exited = tracker.exit_positions(current_prices, lot_size, 'short_call', current_time)
                if puts_exited > 0 or calls_exited > 0:
                    logging.info(f"Regular exit at {current_time}: {puts_exited} puts, {calls_exited} calls")
    
    results_df = pd.DataFrame(tracker.positions)

    logging.info("Analyzing SL diagnostics...")
    sl_percentage = config['strategy']['risk_management']['stop_loss_percentage']
    sl_issues = []
    for pos in tracker.positions:
        if pos.get('entry_price', 0) > 0 and pos.get('max_price', 0) > 0:
            sl_price = pos['entry_price'] * (1 + sl_percentage / 100)
            max_price = pos.get('max_price', 0)
            if max_price >= sl_price and pos['status'] == 'open':
                sl_issues.append({
                    'contract': pos['contract'],
                    'entry': pos['entry_price'],
                    'max_price': max_price,
                    'sl_price': sl_price,
                    'timestamp': pos['timestamp']
                })

    if sl_issues:
        logging.warning('Positions that exceeded SL threshold but remained open:')
        for s in sl_issues[:10]:
            logging.warning(s)
    results_df['pnl'] = round(results_df['pnl'],3)
    
    # Save results to the new directory
    results_path = os.path.join(output_dir, 'backtest_results.csv')
    results_df.to_csv(results_path, index=False)
    
    total_pnl = results_df['pnl'].sum()
    winning_trades = len(results_df[results_df['pnl'] > 0])
    losing_trades = len(results_df[results_df['pnl'] < 0])
    
    logging.info(f"Backtest completed. Total PnL: {total_pnl:.2f}")
    logging.info(f"Total trades: {len(results_df)}, Winning: {winning_trades}, Losing: {losing_trades}")
    logging.info(f"Results saved to {results_path}")
    
    generate_report(results_df, config, output_dir)
    
    return results_df

if __name__ == "__main__":
    results = run_backtest()
