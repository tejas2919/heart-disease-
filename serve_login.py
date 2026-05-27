"""
Simple HTTP server to serve the 3D login page
Run this alongside your Streamlit app for the full login experience
"""

import http.server
import socketserver
import webbrowser
import threading
import time
import os
import json
import csv
from datetime import datetime
import argparse
from urllib.parse import parse_qs

class CustomHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        # Add CORS headers to allow communication with Streamlit
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        super().end_headers()
    
    def do_POST(self):
        if self.path == '/save_login_history':
            self.handle_save_login_history()
        else:
            super().do_POST()
    
    def handle_save_login_history(self):
        try:
            # Read the request body
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            data = json.loads(post_data.decode('utf-8'))
            
            # Extract data
            csv_data = data.get('csvData', '')
            username = data.get('username', 'unknown')
            
            # Create user-specific CSV file
            csv_filename = f"login_history_{username}_{datetime.now().strftime('%Y%m%d')}.csv"
            csv_path = os.path.join(os.getcwd(), 'login_history', csv_filename)
            
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(csv_path), exist_ok=True)
            
            # Check if file exists to determine if we need headers
            file_exists = os.path.exists(csv_path)
            
            # Write to CSV file
            with open(csv_path, 'a', newline='', encoding='utf-8') as csvfile:
                if not file_exists:
                    # Write headers if file is new
                    writer = csv.writer(csvfile)
                    writer.writerow(['Username', 'Date', 'Time', 'Success', 'IP Address', 'User Agent'])
                
                # Parse CSV data and write row
                lines = csv_data.strip().split('\n')
                if len(lines) > 1:  # Skip header line
                    row_data = lines[1].split(',')
                    # Clean up the data (remove quotes)
                    clean_row = [field.strip('"') for field in row_data]
                    writer = csv.writer(csvfile)
                    writer.writerow(clean_row)
            
            # Send success response
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            response = json.dumps({'status': 'success', 'message': 'Login history saved'})
            self.wfile.write(response.encode('utf-8'))
            
        except Exception as e:
            # Send error response
            self.send_response(500)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            response = json.dumps({'status': 'error', 'message': str(e)})
            self.wfile.write(response.encode('utf-8'))

def start_login_server(port=8080):
    """Start the login server on the specified port. Fails fast if port is taken."""
    try:
        with socketserver.TCPServer(("", port), CustomHTTPRequestHandler) as httpd:
            print(f"Login server started at http://localhost:{port}")
            print(f"3D Login page: http://localhost:{port}/login.html")
            print("HeartGuard Pro Login System Ready!")
            print("-" * 50)
            httpd.serve_forever()
    except OSError as e:
        # Fail fast; let the launcher decide on ports
        print(f"Error starting server on port {port}: {e}")
        raise

def open_login_page(port=8080):
    """Open the login page in browser"""
    time.sleep(2)  # Wait for server to start
    webbrowser.open(f'http://localhost:{port}/login.html')

if __name__ == "__main__":
    print("HeartGuard Pro - 3D Login Server")
    print("=" * 50)

    parser = argparse.ArgumentParser(description="Start HeartGuard login server")
    parser.add_argument("--port", type=int, default=int(os.environ.get("LOGIN_PORT", 8080)), help="Port to bind the login server")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the browser")
    args = parser.parse_args()

    # Check if login.html exists
    if not os.path.exists('login.html'):
        print("login.html not found in current directory!")
        print("Please make sure login.html is in the same directory as this script.")
        exit(1)

    # Start server in a separate thread
    server_thread = threading.Thread(target=start_login_server, kwargs={"port": args.port}, daemon=True)
    server_thread.start()

    # Open browser
    if not args.no_browser:
        browser_thread = threading.Thread(target=open_login_page, kwargs={"port": args.port}, daemon=True)
        browser_thread.start()

    try:
        print("Press Ctrl+C to stop the server")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nServer stopped. Goodbye!")
