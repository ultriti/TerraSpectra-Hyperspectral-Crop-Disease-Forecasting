import React, { useState } from 'react';
import { Lock, Mail, User, ShieldCheck } from 'lucide-react';

export default function AuthPage() {
  const [isLogin, setIsLogin] = useState(true);
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [name, setName] = useState('');

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();

    // Choose the correct endpoint based on the tab
    const endpoint = isLogin ? 'login' : 'register';
    const url = `http://localhost:8000/api/auth/${endpoint}`;

    try {
      const response = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email, password })
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || 'Authentication failed');
      }

      if (isLogin) {
        // Save the real JWT token to browser storage
        localStorage.setItem('token', data.access_token);
        alert('Login successful! Token saved.');
      } else {
        alert('Registration successful! Please log in.');
        setIsLogin(true); // Switch to login tab
      }
    } catch (error: any) {
      alert(error.message);
    }
  };

  return (
    <div style={{ display: 'flex', height: '100vh', fontFamily: 'Inter, sans-serif', backgroundColor: '#0f172a' }}>

      {/* Left Side - Branding */}
      <div style={{ flex: 1, display: 'flex', flexDirection: 'column', justifyContent: 'center', padding: '60px', backgroundColor: '#1e293b', color: 'white' }}>
        <ShieldCheck size={64} color="#22c55e" style={{ marginBottom: '24px' }} />
        <h1 style={{ fontSize: '42px', fontWeight: '800', marginBottom: '16px', lineHeight: '1.2' }}>Secure Access to TerraSpectra</h1>
        <p style={{ fontSize: '18px', color: '#94a3b8', maxWidth: '400px', lineHeight: '1.6' }}>
          Role-Based Access Control (RBAC) ensures that only authorized personnel can access geospatial farm data and AI model inferences.
        </p>
      </div>

      {/* Right Side - Form */}
      <div style={{ flex: 1, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
        <div style={{ width: '100%', maxWidth: '420px', backgroundColor: '#1e293b', padding: '40px', borderRadius: '16px', border: '1px solid #334155', boxShadow: '0 25px 50px -12px rgba(0, 0, 0, 0.5)' }}>

          <div style={{ display: 'flex', gap: '16px', marginBottom: '32px', borderBottom: '1px solid #334155', paddingBottom: '16px' }}>
            <button onClick={() => setIsLogin(true)} style={{ background: 'none', border: 'none', color: isLogin ? '#22c55e' : '#64748b', fontSize: '18px', fontWeight: '600', cursor: 'pointer', padding: 0 }}>Sign In</button>
            <button onClick={() => setIsLogin(false)} style={{ background: 'none', border: 'none', color: !isLogin ? '#22c55e' : '#64748b', fontSize: '18px', fontWeight: '600', cursor: 'pointer', padding: 0 }}>Register</button>
          </div>

          <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
            {!isLogin && (
              <div>
                <label style={{ display: 'block', fontSize: '13px', fontWeight: '600', color: '#94a3b8', marginBottom: '8px' }}>Full Name</label>
                <div style={{ position: 'relative' }}>
                  <User size={18} color="#64748b" style={{ position: 'absolute', top: '14px', left: '14px' }} />
                  <input type="text" value={name} onChange={(e) => setName(e.target.value)} placeholder="John Doe" style={{ width: '100%', padding: '12px 12px 12px 42px', backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: '8px', color: 'white', outline: 'none' }} required />
                </div>
              </div>
            )}

            <div>
              <label style={{ display: 'block', fontSize: '13px', fontWeight: '600', color: '#94a3b8', marginBottom: '8px' }}>Email Address</label>
              <div style={{ position: 'relative' }}>
                <Mail size={18} color="#64748b" style={{ position: 'absolute', top: '14px', left: '14px' }} />
                <input type="email" value={email} onChange={(e) => setEmail(e.target.value)} placeholder="admin@terraspectra.com" style={{ width: '100%', padding: '12px 12px 12px 42px', backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: '8px', color: 'white', outline: 'none' }} required />
              </div>
            </div>

            <div>
              <label style={{ display: 'block', fontSize: '13px', fontWeight: '600', color: '#94a3b8', marginBottom: '8px' }}>Password</label>
              <div style={{ position: 'relative' }}>
                <Lock size={18} color="#64748b" style={{ position: 'absolute', top: '14px', left: '14px' }} />
                <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} placeholder="••••••••" style={{ width: '100%', padding: '12px 12px 12px 42px', backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: '8px', color: 'white', outline: 'none' }} required />
              </div>
            </div>

            <button type="submit" style={{ marginTop: '10px', width: '100%', padding: '14px', backgroundColor: '#22c55e', color: '#0f172a', border: 'none', borderRadius: '8px', fontSize: '16px', fontWeight: '700', cursor: 'pointer', transition: 'background-color 0.2s' }}>
              {isLogin ? 'Sign In to Dashboard' : 'Create Account'}
            </button>
          </form>

        </div>
      </div>
    </div>
  );
}