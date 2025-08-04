import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, date
import json
import base64
from PIL import Image
import io
import requests
from groq import Groq
import os
from typing import Dict, List, Optional
import sqlite3
import pytesseract
import cv2
import numpy as np
from io import BytesIO
import time

# Set up Tesseract path (adjust as needed for your system)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Initialize Groq client
def get_groq_client():
    """Initialize Groq client with API key"""
    try:
        # Try to get API key from secrets first, then environment
        if hasattr(st, 'secrets') and 'GROQ_API_KEY' in st.secrets:
            api_key = st.secrets["GROQ_API_KEY"]
        else:
            api_key = os.getenv("GROQ_API_KEY")
        
        if not api_key:
            st.error("⚠️ Please set your Groq API key. See instructions below.")
            st.info("""
            **Option 1: Environment Variable (Recommended)**
            ```
            set GROQ_API_KEY=your_groq_api_key_here
            ```
            
            **Option 2: Create secrets file**
            1. Create folder: `.streamlit`
            2. Create file: `.streamlit/secrets.toml`
            3. Add: `GROQ_API_KEY = "your_groq_api_key_here"`
            
            **Get your free API key at: https://console.groq.com**
            """)
            return None
        return Groq(api_key=api_key)
    except Exception as e:
        st.error(f"Error initializing Groq client: {str(e)}")
        return None

# Database functions
def init_database():
    """Initialize SQLite database for expenses"""
    try:
        conn = sqlite3.connect('expenses.db', timeout=30)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS expenses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                description TEXT NOT NULL,
                category TEXT NOT NULL,
                amount REAL NOT NULL,
                payment_method TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        conn.commit()
        
        # Test the connection
        cursor.execute("SELECT COUNT(*) FROM expenses")
        count = cursor.fetchone()
        
        return True
        
    except sqlite3.Error as e:
        st.error(f"Database initialization error: {str(e)}")
        return False
    finally:
        if 'conn' in locals():
            conn.close()

def save_expense(expense_data):
    """Save expense to database with proper error handling"""
    try:
        conn = sqlite3.connect('expenses.db', timeout=30)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO expenses (date, description, category, amount, payment_method)
            VALUES (?, ?, ?, ?, ?)
        ''', (expense_data['date'], expense_data['description'], 
              expense_data['category'], expense_data['amount'], 
              expense_data.get('payment_method', 'Unknown')))
        conn.commit()
        return True
    except sqlite3.Error as e:
        st.error(f"Database error: {str(e)}")
        return False
    finally:
        if 'conn' in locals():
            conn.close()

def load_expenses():
    """Load all expenses from database"""
    try:
        conn = sqlite3.connect('expenses.db', timeout=30)
        df = pd.read_sql_query('SELECT * FROM expenses ORDER BY date DESC', conn)
        
        # Convert date column to datetime if not empty
        if not df.empty and 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
        
        return df
        
    except sqlite3.Error as e:
        st.error(f"Error loading expenses: {str(e)}")
        return pd.DataFrame()
    finally:
        if 'conn' in locals():
            conn.close()

def delete_expense(expense_id):
    """Delete expense from database"""
    try:
        conn = sqlite3.connect('expenses.db', timeout=30)
        cursor = conn.cursor()
        cursor.execute('DELETE FROM expenses WHERE id = ?', (expense_id,))
        conn.commit()
        return True
    except sqlite3.Error as e:
        st.error(f"Error deleting expense: {str(e)}")
        return False
    finally:
        if 'conn' in locals():
            conn.close()

def clean_json_string(json_str):
    """Clean JSON string by removing comments and fixing common issues"""
    import re
    
    # Remove single-line comments (// comment)
    json_str = re.sub(r'//.*', '', json_str)
    
    # Remove multi-line comments (/* comment */)
    json_str = re.sub(r'/\*.*?\*/', '', json_str, flags=re.DOTALL)
    
    # Remove trailing commas before closing brackets/braces
    json_str = re.sub(r',(\s*[}\]])', r'\1', json_str)
    
    # Clean up any extra whitespace
    json_str = '\n'.join(line.strip() for line in json_str.split('\n') if line.strip())
    
    return json_str

# OCR and Receipt processing functions
def preprocess_image(image):
    """Preprocess image for better OCR results"""
    # Convert PIL image to OpenCV format
    opencv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    
    # Convert to grayscale
    gray = cv2.cvtColor(opencv_image, cv2.COLOR_BGR2GRAY)
    
    # Apply denoising
    denoised = cv2.fastNlMeansDenoising(gray)
    
    # Apply adaptive thresholding for better contrast
    thresh = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY, 11, 2)
    
    # Apply morphological operations to clean up the image
    kernel = np.ones((1, 1), np.uint8)
    processed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    
    return processed

def image_file_to_base64(image):
    buffered = BytesIO()
    image.save(buffered, format="JPEG")
    encoded = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"

def extract_text_from_image(image):
    """Extract text from image using OCR"""
    try:
        # Convert PIL image to OpenCV format
        opencv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(opencv_image, cv2.COLOR_BGR2GRAY)
        gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
        
        # Extract text
        extracted_text = pytesseract.image_to_string(gray)
        
        return extracted_text.strip()
    
    except Exception as e:
        st.error(f"Error extracting text from image: {str(e)}")
        return None

# Receipt scanning with Groq (using extracted text)
def extract_receipt_data_from_text(extracted_text) -> Optional[Dict]:
    """Extract expense data from receipt text using Groq"""
    groq_client = get_groq_client()
    if not groq_client:
        return None
    
    try:
        # Prepare the prompt for receipt data extraction
        prompt = f"""
        Analyze this receipt text and extract the following information in JSON format:
        
        Receipt Text:
        {extracted_text}
        
        Please extract and return ONLY a valid JSON object with this exact structure:
        {{
            "merchant": "Store/Restaurant name",
            "date": "YYYY-MM-DD format (if found, otherwise use today's date)",
            "total_amount": numeric_value_only,
            "items": [
                {{
                    "description": "item description",
                    "amount": numeric_value
                }}
            ],
            "category": "suggested category (Food & Dining, Transportation, Shopping, Entertainment, Healthcare, Utilities, Other)",
            "payment_method": "if visible (Cash, Card, Digital Wallet, Other)"
        }}
        
        Rules:
        1. Extract only information you can clearly identify from the text
        2. For total_amount, use only the final total (not tax or subtotals)
        3. If you cannot determine a value, use reasonable defaults
        4. Category should be one of: Food & Dining, Transportation, Shopping, Entertainment, Healthcare, Utilities, Other
        5. Return ONLY valid JSON with NO COMMENTS or extra text
        6. Do not include // comments or /* comments */ in the JSON
        7. If the text is unclear or not a receipt, return {{"error": "Unable to process receipt text"}}
        
        IMPORTANT: Your response must be ONLY valid JSON without any comments, explanations, or markdown formatting.
        """
        
        # Make API call to Groq using text model
        chat_completion = groq_client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            model="llama3-8b-8192",
            temperature=0.1,
            max_tokens=1000,
        )
        
        # Parse the response
        response_text = chat_completion.choices[0].message.content
        
        # Try to extract JSON from the response
        try:
            # Clean the response text
            response_text = response_text.strip()
            
            # Remove any markdown formatting
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0].strip()
            elif "```" in response_text:
                response_text = response_text.split("```")[1].split("```")[0].strip()
            
            # Find JSON in the response
            start_idx = response_text.find('{')
            end_idx = response_text.rfind('}') + 1
            
            if start_idx != -1 and end_idx != -1:
                json_str = response_text[start_idx:end_idx]
            else:
                json_str = response_text
            
            # Clean JSON string - remove comments and fix common issues
            json_str = clean_json_string(json_str)
            
            receipt_data = json.loads(json_str)
            
            if "error" in receipt_data:
                st.error(f"Receipt processing error: {receipt_data['error']}")
                return None
                
            return receipt_data
            
        except json.JSONDecodeError as e:
            st.error(f"Failed to parse receipt data: {e}")
            st.text("Raw response:")
            st.text(response_text)
            return None
            
    except Exception as e:
        st.error(f"Error processing receipt: {str(e)}")
        return None

# Streamlit app
def main():
    st.set_page_config(
        page_title="Smart Expense Tracker",
        page_icon="💰",
        layout="wide"
    )
    
    # Initialize database
    if not init_database():
        st.stop()
    
    st.title("💰 Smart Expense Tracker")
    st.markdown("Track your expenses with AI-powered receipt scanning!")
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox("Choose a page", 
                               ["📸 Scan Receipt", "➕ Manual Entry", "📊 Analytics", "📋 View Expenses"])
    
    # Debug information
    with st.sidebar.expander("🔍 Debug Information", expanded=False):
        st.write("Session State Keys:", list(st.session_state.keys()))
        
        # Test database connection
        try:
            conn = sqlite3.connect('expenses.db')
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM expenses")
            count = cursor.fetchone()
            st.write(f"Database connection: ✅ ({count[0]} records)")
            conn.close()
        except Exception as e:
            st.write(f"Database connection: ❌ {str(e)}")
    
    if page == "📸 Scan Receipt":
        scan_receipt_page()
    elif page == "➕ Manual Entry":
        manual_entry_page()
    elif page == "📊 Analytics":
        analytics_page()
    elif page == "📋 View Expenses":
        view_expenses_page()

def scan_receipt_page():
    st.header("📸 Scan Receipt")
    st.markdown("Upload a receipt image and let AI extract the expense details!")
    
    uploaded_file = st.file_uploader("Choose a receipt image...", 
                                   type=['png', 'jpg', 'jpeg'],
                                   help="Upload a clear image of your receipt")
    
    if uploaded_file is not None:
        # Display the image
        image = Image.open(uploaded_file)
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.image(image, caption="Uploaded Receipt", use_container_width=True)
        
        with col2:
            if st.button("🔍 Extract Data", type="primary"):
                with st.spinner("Extracting text from receipt..."):
                    # Step 1: Extract text using OCR
                    extracted_text = extract_text_from_image(image)
                
                if extracted_text:
                    st.success("✅ Text extracted successfully!")
                    
                    # Show extracted text in an expander
                    with st.expander("📄 View Extracted Text"):
                        st.text_area("Raw Text", extracted_text, height=150, disabled=True)
                    
                    with st.spinner("Analyzing receipt data with AI..."):
                        # Step 2: Process text with Groq AI
                        receipt_data = extract_receipt_data_from_text(extracted_text)
                
                    if receipt_data:
                        # Store receipt data in session state
                        st.session_state['receipt_data'] = receipt_data
                        st.success("🎉 Receipt data extracted successfully!")
                    else:
                        st.error("❌ Failed to analyze receipt data. Please try manual entry or a clearer image.")
                else:
                    st.error("❌ Failed to extract text from image. Please try a clearer image or manual entry.")
    
    # Display form if receipt data is available in session state
    if 'receipt_data' in st.session_state:
        receipt_data = st.session_state['receipt_data']
        
        # Display extracted data for review
        st.subheader("📝 Extracted Information")
        
        # Create editable form with extracted data
        with st.form("receipt_confirmation"):
            col_a, col_b = st.columns(2)
            
            with col_a:
                merchant = st.text_input("Merchant", value=receipt_data.get('merchant', ''))
                try:
                    if receipt_data.get('date'):
                        expense_date = st.date_input("Date", 
                                                   value=datetime.strptime(receipt_data.get('date'), '%Y-%m-%d').date())
                    else:
                        expense_date = st.date_input("Date", value=date.today())
                except:
                    expense_date = st.date_input("Date", value=date.today())
                
                categories = ["Food & Dining", "Transportation", "Shopping", 
                             "Entertainment", "Healthcare", "Utilities", "Other"]
                category_index = 0
                if receipt_data.get('category') in categories:
                    category_index = categories.index(receipt_data.get('category'))
                
                category = st.selectbox("Category", categories, index=category_index)
            
            with col_b:
                total_amount = st.number_input("Total Amount ($)", 
                                             value=float(receipt_data.get('total_amount', 0)) if receipt_data.get('total_amount') else 0.0, 
                                             min_value=0.01, step=0.01)
                payment_method = st.selectbox("Payment Method", 
                                            ["Card", "Cash", "Digital Wallet", "Other"],
                                            index=0)
                
                # Create description from merchant and items
                desc_value = merchant
                if receipt_data.get('items'):
                    items_desc = ', '.join([item.get('description', '') for item in receipt_data.get('items', [])])
                    desc_value = f"{merchant} - {items_desc}" if items_desc else merchant
                
                description = st.text_area("Description", value=desc_value)
            
            # Show itemized breakdown if available
            if receipt_data.get('items'):
                st.subheader("🧾 Itemized Breakdown")
                items_df = pd.DataFrame(receipt_data['items'])
                st.dataframe(items_df, use_container_width=True)
            
            # Submit button
            col_confirm, col_cancel = st.columns(2)
            with col_confirm:
                submitted = st.form_submit_button("✅ Add Expense", type="primary")
            
            with col_cancel:
                cancelled = st.form_submit_button("❌ Cancel")
        
        # Handle form submission outside the form
        if submitted:
            expense_data = {
                'date': str(expense_date),
                'description': description,
                'category': category,
                'amount': total_amount,
                'payment_method': payment_method
            }
            
            if save_expense(expense_data):
                st.success("💰 Expense added successfully!")
                st.balloons()
                # Clear the session state to reset the form
                if 'receipt_data' in st.session_state:
                    del st.session_state['receipt_data']
                time.sleep(2)  # Brief pause to show success message
                st.rerun()  # Refresh the page
            else:
                st.error("❌ Failed to save expense. Please try again.")

        if cancelled:
            st.info("Receipt scanning cancelled.")
            if 'receipt_data' in st.session_state:
                del st.session_state['receipt_data']
            st.rerun()

def manual_entry_page():
    st.header("➕ Manual Entry")
    st.markdown("Manually add your expenses")
    
    with st.form("manual_expense_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            expense_date = st.date_input("Date", value=date.today())
            description = st.text_input("Description", placeholder="e.g., Lunch at restaurant")
            category = st.selectbox("Category", 
                                  ["Food & Dining", "Transportation", "Shopping", 
                                   "Entertainment", "Healthcare", "Utilities", "Other"])
        
        with col2:
            amount = st.number_input("Amount ($)", min_value=0.01, step=0.01)
            payment_method = st.selectbox("Payment Method", 
                                        ["Card", "Cash", "Digital Wallet", "Other"])
        
        submitted = st.form_submit_button("💰 Add Expense", type="primary")
    
    if submitted:
        if description and amount > 0:
            expense_data = {
                'date': str(expense_date),
                'description': description,
                'category': category,
                'amount': amount,
                'payment_method': payment_method
            }
            if save_expense(expense_data):
                st.success("Expense added successfully!")
                st.balloons()
                time.sleep(1)
                st.rerun()
            else:
                st.error("Failed to save expense. Please try again.")
        else:
            st.error("Please fill in all required fields!")

def analytics_page():
    st.header("📊 Analytics Dashboard")
    
    # Load expenses
    df = load_expenses()
    
    if df.empty:
        st.info("No expenses recorded yet. Add some expenses to see analytics!")
        return
    
    # Convert date column to datetime
    if not df.empty:
        df['date'] = pd.to_datetime(df['date'])
        df['month'] = df['date'].dt.to_period('M')
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_expenses = df['amount'].sum()
        st.metric("Total Expenses", f"${total_expenses:,.2f}")
    
    with col2:
        avg_expense = df['amount'].mean()
        st.metric("Average Expense", f"${avg_expense:.2f}")
    
    with col3:
        total_transactions = len(df)
        st.metric("Total Transactions", total_transactions)
    
    with col4:
        current_month_expenses = df[df['month'] == df['month'].max()]['amount'].sum()
        st.metric("This Month", f"${current_month_expenses:,.2f}")
    
    # Charts
    col_left, col_right = st.columns(2)
    
    with col_left:
        # Category breakdown
        st.subheader("💳 Expenses by Category")
        category_totals = df.groupby('category')['amount'].sum().reset_index()
        fig_pie = px.pie(category_totals, values='amount', names='category', 
                        title="Spending Distribution")
        st.plotly_chart(fig_pie, use_container_width=True)
    
    with col_right:
        # Monthly trend
        st.subheader("📈 Monthly Spending Trend")
        monthly_expenses = df.groupby('month')['amount'].sum().reset_index()
        monthly_expenses['month_str'] = monthly_expenses['month'].astype(str)
        fig_line = px.line(monthly_expenses, x='month_str', y='amount', 
                          title="Monthly Expenses", markers=True)
        fig_line.update_xaxes(title="Month")
        fig_line.update_yaxes(title="Amount ($)")
        st.plotly_chart(fig_line, use_container_width=True)
    
    # Payment method analysis
    st.subheader("💰 Payment Method Analysis")
    payment_analysis = df.groupby('payment_method')['amount'].sum().reset_index()
    fig_bar = px.bar(payment_analysis, x='payment_method', y='amount', 
                     title="Spending by Payment Method")
    st.plotly_chart(fig_bar, use_container_width=True)
    
    # Recent high expenses
    st.subheader("🔍 Highest Expenses (Last 30 days)")
    recent_df = df[df['date'] >= (datetime.now() - pd.Timedelta(days=30))]
    if not recent_df.empty:
        top_expenses = recent_df.nlargest(5, 'amount')[['date', 'description', 'category', 'amount']]
        top_expenses['date'] = top_expenses['date'].dt.strftime('%Y-%m-%d')
        st.dataframe(top_expenses, use_container_width=True)

def view_expenses_page():
    st.header("📋 View & Manage Expenses")
    
    # Load expenses
    df = load_expenses()
    
    if df.empty:
        st.info("No expenses recorded yet!")
        return
    
    # Filters
    col1, col2, col3 = st.columns(3)
    
    with col1:
        categories = ['All'] + df['category'].unique().tolist()
        selected_category = st.selectbox("Filter by Category", categories)
    
    with col2:
        payment_methods = ['All'] + df['payment_method'].unique().tolist()
        selected_payment = st.selectbox("Filter by Payment Method", payment_methods)
    
    with col3:
        if not df.empty:
            min_date = df['date'].min().date()
            max_date = df['date'].max().date()
            date_range = st.date_input("Date Range", 
                                     value=[min_date, max_date],
                                     help="Select date range to filter expenses")
        else:
            date_range = st.date_input("Date Range", 
                                     help="Select date range to filter expenses")
    
    # Apply filters
    filtered_df = df.copy()
    
    if selected_category != 'All':
        filtered_df = filtered_df[filtered_df['category'] == selected_category]
    
    if selected_payment != 'All':
        filtered_df = filtered_df[filtered_df['payment_method'] == selected_payment]
    
    if len(date_range) == 2:
        start_date, end_date = date_range
        filtered_df = filtered_df[
            (pd.to_datetime(filtered_df['date']).dt.date >= start_date) &
            (pd.to_datetime(filtered_df['date']).dt.date <= end_date)
        ]
    
    # Display filtered expenses
    st.subheader(f"📊 Found {len(filtered_df)} expenses")
    
    if not filtered_df.empty:
        # Summary
        total_filtered = filtered_df['amount'].sum()
        st.metric("Total Amount", f"${total_filtered:,.2f}")
        
        # Expenses table with delete option
        for idx, row in filtered_df.iterrows():
            with st.container():
                col1, col2, col3, col4, col5 = st.columns([3, 2, 1, 1, 1])
                
                with col1:
                    st.write(f"**{row['description']}**")
                    st.caption(f"{row['date'].strftime('%Y-%m-%d') if hasattr(row['date'], 'strftime') else row['date']} • {row['category']}")
                
                with col2:
                    st.write(f"${row['amount']:.2f}")
                    st.caption(row['payment_method'])
                
                with col5:
                    if st.button("🗑️", key=f"delete_{row['id']}", help="Delete expense"):
                        if delete_expense(row['id']):
                            st.success("Expense deleted!")
                            time.sleep(1)
                            st.rerun()
                        else:
                            st.error("Failed to delete expense.")
                
                st.divider()

# Run the app
if __name__ == "__main__":
    main()