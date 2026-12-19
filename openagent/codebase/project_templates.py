"""Source templates used by CodeQ project generation."""

EMPTY_LOGIN_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="Secure account sign in">
  <title>Sign in</title>
  <link rel="stylesheet" href="styles.css">
</head>
<body>
  <main class="auth-shell">
    <section class="auth-intro" aria-labelledby="welcome-title">
      <a class="brand" href="#" aria-label="Home"><span aria-hidden="true">O</span> Orbit</a>
      <div>
        <p class="eyebrow">Private workspace</p>
        <h1 id="welcome-title">Welcome back.</h1>
        <p>Sign in to continue to your projects, notes, and saved work.</p>
      </div>
      <p class="privacy-note">Your session remains on this device.</p>
    </section>
    <section class="auth-panel" aria-labelledby="form-title">
      <form id="login-form" novalidate>
        <header>
          <p class="eyebrow">Account access</p>
          <h2 id="form-title">Sign in</h2>
          <p>Use the email address connected to your account.</p>
        </header>
        <div class="field">
          <label for="email">Email address</label>
          <input id="email" name="email" type="email" autocomplete="email" inputmode="email" required aria-describedby="email-error">
          <small id="email-error" class="field-error" aria-live="polite"></small>
        </div>
        <div class="field">
          <div class="label-row"><label for="password">Password</label><a href="#">Forgot password?</a></div>
          <div class="password-control">
            <input id="password" name="password" type="password" autocomplete="current-password" minlength="8" required aria-describedby="password-error">
            <button id="toggle-password" class="text-button" type="button" aria-controls="password" aria-pressed="false">Show</button>
          </div>
          <small id="password-error" class="field-error" aria-live="polite"></small>
        </div>
        <label class="remember"><input name="remember" type="checkbox"> Keep me signed in</label>
        <button class="primary-button" type="submit">Continue</button>
        <p id="form-status" class="form-status" role="status" aria-live="polite"></p>
        <p class="account-link">New here? <a href="#">Create an account</a></p>
      </form>
    </section>
  </main>
  <script src="app.js"></script>
</body>
</html>
"""

EMPTY_LOGIN_CSS = """* { box-sizing: border-box; }
:root { color-scheme: light; font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #172033; background: #edf2f8; }
body { margin: 0; min-width: 320px; min-height: 100vh; }
a { color: #145dc1; text-underline-offset: 3px; }
button, input { font: inherit; }
.auth-shell { min-height: 100vh; display: grid; grid-template-columns: minmax(280px, .9fr) minmax(440px, 1.1fr); }
.auth-intro { display: flex; flex-direction: column; justify-content: space-between; gap: 3rem; padding: clamp(2rem, 5vw, 5rem); color: white; background: #102a43; }
.brand { display: inline-flex; align-items: center; gap: .7rem; width: fit-content; color: white; font-weight: 750; text-decoration: none; }
.brand span { display: grid; place-items: center; width: 2rem; height: 2rem; border: 1px solid #8fc5ff; border-radius: 7px; background: #1768c4; }
.auth-intro h1 { max-width: 620px; margin: .3rem 0 .8rem; font-size: clamp(2.5rem, 6vw, 5.4rem); line-height: .98; }
.auth-intro p { max-width: 520px; color: #c8d9e8; line-height: 1.65; }
.eyebrow { margin: 0; color: #4177b7; font-size: .76rem; font-weight: 750; letter-spacing: .08em; text-transform: uppercase; }
.privacy-note { margin: 0; font-size: .88rem; }
.auth-panel { display: grid; place-items: center; padding: clamp(1.25rem, 6vw, 5rem); background: #f8fafc; }
form { width: min(100%, 440px); display: grid; gap: 1.2rem; }
form header { margin-bottom: .4rem; }
form h2 { margin: .35rem 0 .5rem; font-size: 2rem; }
form header p:last-child, .account-link { color: #66758a; }
.field { display: grid; gap: .45rem; }
.field label, .remember { font-size: .9rem; font-weight: 650; }
.label-row { display: flex; align-items: center; justify-content: space-between; gap: 1rem; }
.label-row a { font-size: .85rem; }
input { width: 100%; min-height: 48px; border: 1px solid #bcc8d6; border-radius: 7px; padding: .72rem .85rem; color: #172033; background: white; outline: none; transition: border-color .16s, box-shadow .16s; }
input:focus { border-color: #1768c4; box-shadow: 0 0 0 3px rgba(23, 104, 196, .15); }
input[aria-invalid="true"] { border-color: #b42318; }
.password-control { position: relative; }
.password-control input { padding-right: 4.3rem; }
.text-button { position: absolute; top: 50%; right: .45rem; transform: translateY(-50%); border: 0; padding: .45rem; color: #145dc1; background: transparent; cursor: pointer; }
.remember { display: flex; align-items: center; gap: .65rem; width: fit-content; color: #45556c; }
.remember input { width: 1rem; min-height: 1rem; accent-color: #1768c4; }
.primary-button { min-height: 50px; border: 0; border-radius: 7px; color: white; font-weight: 750; background: #1768c4; cursor: pointer; transition: background .16s, transform .16s; }
.primary-button:hover { background: #1057a7; }
.primary-button:active { transform: translateY(1px); }
.field-error { min-height: 1.1em; color: #b42318; }
.form-status { min-height: 1.3em; margin: -.3rem 0 0; color: #17643a; }
.account-link { margin: 0; text-align: center; }
@media (max-width: 780px) { .auth-shell { grid-template-columns: 1fr; } .auth-intro { min-height: 245px; padding: 1.5rem; gap: 1.5rem; } .auth-intro h1 { font-size: clamp(2.3rem, 13vw, 4rem); } .privacy-note { display: none; } .auth-panel { place-items: start center; padding: 2rem 1.25rem 3rem; } }
@media (prefers-reduced-motion: reduce) { * { scroll-behavior: auto !important; transition: none !important; } }
"""

EMPTY_LOGIN_JS = """const form = document.querySelector('#login-form');
const email = document.querySelector('#email');
const password = document.querySelector('#password');
const toggle = document.querySelector('#toggle-password');
const status = document.querySelector('#form-status');

function showError(input, message) {
  input.setAttribute('aria-invalid', message ? 'true' : 'false');
  document.querySelector(`#${input.id}-error`).textContent = message;
}

toggle.addEventListener('click', () => {
  const visible = password.type === 'text';
  password.type = visible ? 'password' : 'text';
  toggle.textContent = visible ? 'Show' : 'Hide';
  toggle.setAttribute('aria-pressed', String(!visible));
});

form.addEventListener('submit', event => {
  event.preventDefault();
  showError(email, email.validity.valid ? '' : 'Enter a valid email address.');
  showError(password, password.value.length >= 8 ? '' : 'Password must contain at least 8 characters.');
  status.textContent = form.checkValidity() ? 'Form validated. Connect this page to your authentication endpoint.' : '';
  if (!form.checkValidity()) form.querySelector(':invalid')?.focus();
});
"""

STATIC_SITE_CSS = """* { box-sizing: border-box; }
:root { color-scheme: light; font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #172033; background: #f4f7fb; }
html { scroll-behavior: smooth; }
body { margin: 0; min-width: 320px; min-height: 100vh; background: #f4f7fb; }
a { color: inherit; }
button { font: inherit; }
.site-header { position: sticky; top: 0; z-index: 10; border-bottom: 1px solid #dbe3ed; background: rgba(255,255,255,.96); }
.nav-shell { width: min(1120px, calc(100% - 2rem)); min-height: 72px; margin: auto; display: flex; align-items: center; justify-content: space-between; gap: 2rem; }
.brand { display: inline-flex; align-items: center; gap: .7rem; font-weight: 800; text-decoration: none; }
.brand-mark { display: grid; place-items: center; width: 34px; height: 34px; border-radius: 7px; color: white; background: #1261a6; }
.site-nav { display: flex; align-items: center; gap: .35rem; }
.site-nav a { padding: .6rem .8rem; border-radius: 6px; color: #506176; font-size: .92rem; font-weight: 650; text-decoration: none; }
.site-nav a:hover, .site-nav a[aria-current="page"] { color: #0d4f88; background: #e9f2fa; }
.menu-button { display: none; border: 1px solid #c9d4e2; border-radius: 6px; padding: .55rem .7rem; color: #18344f; background: white; cursor: pointer; }
main { min-height: calc(100vh - 142px); }
.hero { padding: clamp(4rem, 10vw, 8rem) 1rem; color: white; background: #12395b; }
.hero-inner, .content-grid { width: min(1120px, 100%); margin: auto; }
.eyebrow { margin: 0 0 .8rem; color: #8bc8f5; font-size: .76rem; font-weight: 800; letter-spacing: .08em; text-transform: uppercase; }
h1 { max-width: 760px; margin: 0; font-size: clamp(2.5rem, 7vw, 5.4rem); line-height: 1; }
.hero p:last-child { max-width: 650px; margin: 1.4rem 0 0; color: #d2e5f4; font-size: clamp(1rem, 2vw, 1.18rem); line-height: 1.75; }
.content { padding: clamp(3rem, 7vw, 6rem) 1rem; }
.content-grid { display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(250px, .65fr); gap: clamp(2rem, 6vw, 5rem); align-items: start; }
.content h2 { margin: 0 0 1rem; font-size: clamp(1.7rem, 4vw, 2.6rem); }
.content p { color: #526276; line-height: 1.75; }
.feature-list { display: grid; gap: .8rem; margin: 1.7rem 0 0; padding: 0; list-style: none; }
.feature-list li { border-left: 3px solid #1870b9; padding: .75rem 1rem; background: white; box-shadow: 0 1px 2px rgba(20,45,70,.06); }
.side-note { border: 1px solid #d9e3ed; border-radius: 8px; padding: 1.4rem; background: white; }
.side-note strong { display: block; margin-bottom: .45rem; color: #164f80; }
.site-footer { min-height: 70px; display: grid; place-items: center; border-top: 1px solid #dbe3ed; padding: 1rem; color: #627286; background: white; }
@media (max-width: 760px) { .menu-button { display: inline-flex; } .site-nav { position: absolute; top: 64px; right: 1rem; left: 1rem; display: none; align-items: stretch; flex-direction: column; border: 1px solid #d5dfeb; border-radius: 8px; padding: .55rem; background: white; box-shadow: 0 16px 38px rgba(18,57,91,.16); } .site-nav[data-open="true"] { display: flex; } .content-grid { grid-template-columns: 1fr; } }
@media (prefers-reduced-motion: reduce) { html { scroll-behavior: auto; } * { transition: none !important; } }
"""

STATIC_SITE_JS = """const menuButton = document.querySelector('.menu-button');
const navigation = document.querySelector('.site-nav');

menuButton?.addEventListener('click', () => {
  const isOpen = navigation.dataset.open === 'true';
  navigation.dataset.open = String(!isOpen);
  menuButton.setAttribute('aria-expanded', String(!isOpen));
});

navigation?.addEventListener('click', event => {
  if (event.target.closest('a')) {
    navigation.dataset.open = 'false';
    menuButton?.setAttribute('aria-expanded', 'false');
  }
});
"""

REACT_LOGIN_PACKAGE = """{
  "name": "responsive-login",
  "private": true,
  "version": "0.1.0",
  "type": "module",
  "scripts": {
    "dev": "vite",
    "build": "vite build",
    "preview": "vite preview"
  },
  "dependencies": {
    "@vitejs/plugin-react": "latest",
    "vite": "latest",
    "react": "latest",
    "react-dom": "latest"
  },
  "devDependencies": {}
}
"""

REACT_LOGIN_INDEX = """<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <meta name="theme-color" content="#0b1628">
  <title>Sign in</title>
</head>
<body>
  <div id="root"></div>
  <script type="module" src="/src/main.jsx"></script>
</body>
</html>
"""

REACT_LOGIN_MAIN = """import React from 'react';
import { createRoot } from 'react-dom/client';
import App from './App.jsx';
import './styles.css';

createRoot(document.getElementById('root')).render(
  <React.StrictMode><App /></React.StrictMode>,
);
"""

REACT_LOGIN_APP = """import { useState } from 'react';

export default function App() {
  const [showPassword, setShowPassword] = useState(false);
  const [errors, setErrors] = useState({});
  const [message, setMessage] = useState('');

  function submit(event) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    const email = String(data.get('email') || '').trim();
    const password = String(data.get('password') || '');
    const nextErrors = {};
    if (!/^\\S+@\\S+\\.\\S+$/.test(email)) nextErrors.email = 'Enter a valid email address.';
    if (password.length < 8) nextErrors.password = 'Use at least 8 characters.';
    setErrors(nextErrors);
    setMessage(Object.keys(nextErrors).length ? '' : 'Details validated and ready for your authentication API.');
  }

  return (
    <main className="login-shell">
      <section className="login-context" aria-labelledby="welcome-title">
        <a className="brand" href="#" aria-label="Northstar home"><span>N</span> Northstar</a>
        <div>
          <p className="eyebrow">Secure workspace</p>
          <h1 id="welcome-title">Welcome back.</h1>
          <p>Sign in to continue to your projects, reports, and team workspace.</p>
        </div>
        <small>Your session stays protected on this device.</small>
      </section>
      <section className="form-panel">
        <form onSubmit={submit} noValidate>
          <header><p className="eyebrow">Account access</p><h2>Sign in</h2><p>Use the email connected to your account.</p></header>
          <label>Email address<input name="email" type="email" autoComplete="email" aria-invalid={Boolean(errors.email)} />{errors.email && <span role="alert">{errors.email}</span>}</label>
          <label>Password<div className="password-field"><input name="password" type={showPassword ? 'text' : 'password'} autoComplete="current-password" aria-invalid={Boolean(errors.password)} /><button type="button" onClick={() => setShowPassword(value => !value)}>{showPassword ? 'Hide' : 'Show'}</button></div>{errors.password && <span role="alert">{errors.password}</span>}</label>
          <div className="form-row"><label className="check"><input name="remember" type="checkbox" /> Remember me</label><a href="#">Forgot password?</a></div>
          <button className="submit" type="submit">Continue</button>
          <p className="status" role="status">{message}</p>
          <p className="create">New here? <a href="#">Create an account</a></p>
        </form>
      </section>
    </main>
  );
}
"""

REACT_LOGIN_CSS = """* { box-sizing: border-box; }
:root { font-family: Inter, ui-sans-serif, system-ui, sans-serif; color: #152033; background: #f4f7fb; }
body { margin: 0; min-width: 320px; min-height: 100vh; }
button, input { font: inherit; }
a { color: #1764c0; text-underline-offset: 3px; }
.login-shell { min-height: 100vh; display: grid; grid-template-columns: minmax(300px, .9fr) minmax(440px, 1.1fr); }
.login-context { display: flex; flex-direction: column; justify-content: space-between; gap: 3rem; padding: clamp(2rem, 5vw, 5rem); color: white; background: #0b2748; }
.brand { display: inline-flex; align-items: center; gap: .7rem; width: fit-content; color: white; font-weight: 750; text-decoration: none; }
.brand span { display: grid; place-items: center; width: 2.1rem; aspect-ratio: 1; border: 1px solid #91c8ff; border-radius: 7px; background: #1764c0; }
.login-context h1 { margin: .35rem 0 .8rem; font-size: clamp(2.7rem, 6vw, 5.5rem); line-height: 1; }
.login-context p, .login-context small { max-width: 34rem; color: #c8d9ea; line-height: 1.65; }
.eyebrow { margin: 0; color: #4c79ad; font-size: .75rem; font-weight: 800; text-transform: uppercase; }
.form-panel { display: grid; place-items: center; padding: clamp(1.5rem, 6vw, 5rem); }
form { width: min(100%, 440px); display: grid; gap: 1.15rem; }
form header { margin-bottom: .5rem; } form h2 { margin: .35rem 0; font-size: 2rem; } form header p:last-child, .create { color: #68778b; }
form > label { display: grid; gap: .45rem; font-size: .9rem; font-weight: 700; }
input { width: 100%; min-height: 48px; padding: .75rem .85rem; border: 1px solid #bdc9d8; border-radius: 7px; background: white; outline: none; }
input:focus { border-color: #1764c0; box-shadow: 0 0 0 3px rgb(23 100 192 / 15%); } input[aria-invalid="true"] { border-color: #b42318; }
label > span { color: #b42318; font-size: .8rem; font-weight: 500; }
.password-field { position: relative; } .password-field input { padding-right: 4rem; } .password-field button { position: absolute; right: .4rem; top: 50%; transform: translateY(-50%); border: 0; color: #1764c0; background: transparent; cursor: pointer; }
.form-row { display: flex; align-items: center; justify-content: space-between; gap: 1rem; font-size: .88rem; } .check { display: flex; align-items: center; gap: .55rem; } .check input { width: 1rem; min-height: 1rem; }
.submit { min-height: 50px; border: 0; border-radius: 7px; color: white; font-weight: 750; background: #1764c0; cursor: pointer; } .submit:hover { background: #1055a5; }
.status { min-height: 1.25rem; margin: -.25rem 0; color: #17643a; } .create { margin: 0; text-align: center; }
@media (max-width: 780px) { .login-shell { grid-template-columns: 1fr; } .login-context { min-height: 250px; padding: 1.5rem; gap: 1.5rem; } .login-context h1 { font-size: clamp(2.5rem, 13vw, 4rem); } .login-context small { display: none; } .form-panel { place-items: start center; padding: 2rem 1.25rem 3rem; } }
@media (prefers-reduced-motion: reduce) { * { scroll-behavior: auto !important; transition: none !important; } }
"""

DJANGO_MANAGE = """#!/usr/bin/env python
import os
import sys


if __name__ == "__main__":
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
    from django.core.management import execute_from_command_line
    execute_from_command_line(sys.argv)
"""

DJANGO_SETTINGS = """from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SECRET_KEY = "development-only-change-me"
DEBUG = True
ALLOWED_HOSTS = ["127.0.0.1", "localhost"]
ROOT_URLCONF = "config.urls"
WSGI_APPLICATION = "config.wsgi.application"
INSTALLED_APPS = [
    "django.contrib.contenttypes",
    "django.contrib.staticfiles",
    "pages",
]
MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.middleware.common.CommonMiddleware",
]
TEMPLATES = [{
    "BACKEND": "django.template.backends.django.DjangoTemplates",
    "DIRS": [BASE_DIR / "templates"],
    "APP_DIRS": True,
    "OPTIONS": {"context_processors": []},
}]
DATABASES = {"default": {"ENGINE": "django.db.backends.sqlite3", "NAME": BASE_DIR / "db.sqlite3"}}
STATIC_URL = "static/"
STATICFILES_DIRS = [BASE_DIR / "static"]
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
"""

DJANGO_ROOT_URLS = """from django.urls import include, path

urlpatterns = [path("", include("pages.urls"))]
"""

DJANGO_WSGI = """import os

from django.core.wsgi import get_wsgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
application = get_wsgi_application()
"""

DJANGO_SITE_CSS = """* { box-sizing: border-box; }
:root { font-family: Inter, ui-sans-serif, system-ui, sans-serif; color: #182536; background: #f5f7fa; }
body { margin: 0; min-width: 320px; min-height: 100vh; }
.site-header { position: sticky; top: 0; z-index: 10; border-bottom: 1px solid #dce3eb; background: rgba(255,255,255,.96); }
.nav-shell { width: min(1120px, calc(100% - 2rem)); min-height: 68px; margin: auto; display: flex; align-items: center; justify-content: space-between; gap: 2rem; }
.brand { display: flex; align-items: center; gap: .65rem; color: #17324d; font-weight: 800; text-decoration: none; }
.brand span { display: grid; place-items: center; width: 32px; height: 32px; border-radius: 7px; color: white; background: #17679f; }
nav { display: flex; gap: .35rem; } nav a { border-radius: 6px; padding: .55rem .75rem; color: #536578; font-weight: 650; text-decoration: none; } nav a:hover { color: #0f568a; background: #e9f2f8; }
.menu-button { display: none; border: 1px solid #cad5e1; border-radius: 6px; padding: .5rem .7rem; background: white; }
.hero { padding: clamp(4rem, 10vw, 8rem) 1rem; color: white; background: #123a5a; }.hero > div,.content { width: min(1120px,100%); margin: auto; }
.eyebrow { margin: 0 0 .7rem; color: #86c8ef; font-size: .76rem; font-weight: 800; text-transform: uppercase; } h1 { margin: 0; font-size: clamp(2.8rem,8vw,5.8rem); } .hero p:last-child { max-width: 650px; color: #d4e7f3; font-size: 1.1rem; line-height: 1.7; }
.content { min-height: 300px; padding: clamp(3rem,7vw,6rem) 1rem; }.content h2 { font-size: 2rem; }.content p { max-width: 700px; color: #58697b; line-height: 1.75; }
footer { border-top: 1px solid #dce3eb; padding: 1.5rem; color: #657587; text-align: center; }
@media (max-width: 680px) { .menu-button { display: block; } nav { position: absolute; top: 61px; right: 1rem; left: 1rem; display: none; flex-direction: column; border: 1px solid #d5dee8; border-radius: 8px; padding: .5rem; background: white; box-shadow: 0 16px 34px rgba(18,58,90,.16); } nav.open { display: flex; } }
"""

DJANGO_SITE_JS = """(function ($) {
  'use strict';
  $('.menu-button').on('click', function () {
    const $navigation = $('#primary-nav');
    const open = !$navigation.hasClass('open');
    $navigation.toggleClass('open', open);
    $(this).attr('aria-expanded', String(open));
  });
  $('#primary-nav a').on('click', function () {
    $('#primary-nav').removeClass('open');
    $('.menu-button').attr('aria-expanded', 'false');
  });
})(window.jQuery);
"""
