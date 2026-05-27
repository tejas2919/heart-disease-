"""
HeartGuard Pro - Complete Startup Script
This script starts both the login server and Streamlit app with proper configuration
"""

import subprocess
import threading
import time
import webbrowser
import os
import sys
import signal
import atexit
from pathlib import Path
import socket

class HeartGuardLauncher:
    def __init__(self):
        self.login_port = 8080
        self.streamlit_port = 8501
        self.login_process = None
        self.streamlit_process = None
        self.running = True
        
        # Register cleanup function
        atexit.register(self.cleanup)
        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)
    
    def signal_handler(self, signum, frame):
        """Handle shutdown signals"""
        print("\n🛑 Shutting down HeartGuard Pro...")
        self.running = False
        self.cleanup()
        sys.exit(0)
    
    def cleanup(self):
        """Clean up processes"""
        if self.login_process:
            try:
                self.login_process.terminate()
                self.login_process.wait(timeout=5)
            except:
                self.login_process.kill()
        
        if self.streamlit_process:
            try:
                self.streamlit_process.terminate()
                self.streamlit_process.wait(timeout=5)
            except:
                self.streamlit_process.kill()

    def find_free_port(self, preferred_port: int) -> int:
        """Find a free TCP port starting from preferred_port."""
        port = preferred_port
        while True:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                try:
                    s.bind(("localhost", port))
                    return port
                except OSError:
                    port += 1
    
    def check_files(self):
        """Check if required files exist"""
        required_files = [
            'login.html',
            'main_advanced.py',
            'serve_login.py',
            'heart_model.pkl',
            'scaler.pkl',
            'feature_names.pkl'
        ]
        
        missing_files = []
        for file in required_files:
            if not os.path.exists(file):
                missing_files.append(file)
        
        if missing_files:
            print("❌ Missing required files:")
            for file in missing_files:
                print(f"   - {file}")
            return False
        
        return True
    
    def start_login_server(self):
        """Start the login server"""
        try:
            # Ensure port is free or choose a new one
            self.login_port = self.find_free_port(self.login_port)
            print(f"🚀 Starting login server on port {self.login_port}...")
            self.login_process = subprocess.Popen([
                sys.executable, 'serve_login.py', '--port', str(self.login_port), '--no-browser'
            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env={**os.environ, 'LOGIN_PORT': str(self.login_port)})
            
            # Wait a moment for server to start
            time.sleep(3)
            
            if self.login_process.poll() is None:
                print(f"✅ Login server started successfully on http://localhost:{self.login_port}")
                return True
            else:
                # Get error output
                stdout, stderr = self.login_process.communicate()
                print("❌ Failed to start login server")
                if stderr:
                    print(f"Error: {stderr}")
                if stdout:
                    print(f"Output: {stdout}")
                return False
                
        except Exception as e:
            print(f"❌ Error starting login server: {e}")
            return False
    
    def start_streamlit_app(self):
        """Start the Streamlit app"""
        try:
            # Ensure port is free or choose a new one
            self.streamlit_port = self.find_free_port(self.streamlit_port)
            print(f"🚀 Starting Streamlit app on port {self.streamlit_port}...")
            
            # Set environment variables for Streamlit
            env = os.environ.copy()
            env['STREAMLIT_SERVER_PORT'] = str(self.streamlit_port)
            env['STREAMLIT_SERVER_ADDRESS'] = 'localhost'
            env['STREAMLIT_SERVER_HEADLESS'] = 'true'
            env['STREAMLIT_BROWSER_GATHER_USAGE_STATS'] = 'false'
            env['LOGIN_PORT'] = str(self.login_port)
            
            self.streamlit_process = subprocess.Popen([
                sys.executable, '-m', 'streamlit', 'run', 'main_advanced.py',
                '--server.port', str(self.streamlit_port),
                '--server.address', 'localhost',
                '--server.headless', 'true',
                '--browser.gatherUsageStats', 'false'
            ], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            
            # Wait for Streamlit to start
            time.sleep(5)
            
            if self.streamlit_process.poll() is None:
                print(f"✅ Streamlit app started successfully on http://localhost:{self.streamlit_port}")
                return True
            else:
                print("❌ Failed to start Streamlit app")
                return False
                
        except Exception as e:
            print(f"❌ Error starting Streamlit app: {e}")
            return False
    
    def open_browser(self):
        """Open browser to login page"""
        time.sleep(3)  # Wait for servers to be ready
        try:
            webbrowser.open(f'http://localhost:{self.login_port}/login.html')
            print(f"🌐 Opening login page: http://localhost:{self.login_port}/login.html")
        except Exception as e:
            print(f"❌ Could not open browser: {e}")
            print(f"Please manually open: http://localhost:{self.login_port}/login.html")
    
    def monitor_processes(self):
        """Monitor processes and restart if needed"""
        while self.running:
            time.sleep(5)
            
            # Check login server
            if self.login_process and self.login_process.poll() is not None:
                print("⚠️ Login server stopped unexpectedly, restarting...")
                self.start_login_server()
            
            # Check Streamlit app
            if self.streamlit_process and self.streamlit_process.poll() is not None:
                print("⚠️ Streamlit app stopped unexpectedly, restarting...")
                self.start_streamlit_app()
    
    def run(self):
        """Main run method"""
        print("🫀 HeartGuard Pro - Complete System Launcher")
        print("=" * 50)
        
        # Check required files
        if not self.check_files():
            print("\n❌ Please ensure all required files are present before running.")
            return False
        
        print("✅ All required files found")
        
        # Start login server
        if not self.start_login_server():
            return False
        
        # Start Streamlit app
        if not self.start_streamlit_app():
            return False
        
        # Open browser
        browser_thread = threading.Thread(target=self.open_browser, daemon=True)
        browser_thread.start()
        
        print("\n🎉 HeartGuard Pro is now running!")
        print("=" * 50)
        print(f"🔐 Login Page: http://localhost:{self.login_port}/login.html")
        print(f"🫀 Main App: http://localhost:{self.streamlit_port}")
        print("\n📋 Default Login Credentials:")
        print("   Username: admin | Password: Admin@12345")
        print("   Username: demo  | Password: Demo@12345")
        print("\nPress Ctrl+C to stop all services")
        print("-" * 50)
        
        # Monitor processes
        try:
            self.monitor_processes()
        except KeyboardInterrupt:
            print("\n🛑 Shutting down...")
            self.cleanup()
        
        return True

def main():
    """Main entry point"""
    launcher = HeartGuardLauncher()
    success = launcher.run()
    
    if not success:
        print("\n❌ Failed to start HeartGuard Pro")
        sys.exit(1)

if __name__ == "__main__":
    main()
