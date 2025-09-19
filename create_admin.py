# -*- coding: utf-8 -*-
import sqlite3
from werkzeug.security import generate_password_hash
import os

def create_admin_user():
    # Delete existing database file if it exists
    if os.path.exists('users.db'):
        os.remove('users.db')
        print("Removed existing database file")
    
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    
    # Create users table with correct structure
    c.execute('''CREATE TABLE users
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  username TEXT UNIQUE NOT NULL,
                  password TEXT NOT NULL,
                  role TEXT NOT NULL,
                  name TEXT,
                  email TEXT,
                  mobile TEXT)''')
    
    # Create new admin user
    admin_username = 'admin'
    admin_password = 'admin123'
    hashed_password = generate_password_hash(admin_password)
    
    c.execute('INSERT INTO users (username, password, role, name) VALUES (?, ?, ?, ?)',
             (admin_username, hashed_password, 'admin', 'System Admin'))
    
    conn.commit()
    conn.close()
    print("Admin user created successfully!")
    print(f"Username: {admin_username}")
    print(f"Password: {admin_password}")

if __name__ == '__main__':
    create_admin_user() 