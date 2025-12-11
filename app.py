from flask import Flask, request, jsonify, render_template, redirect, url_for, session
import requests
import json
import os
import base64
import gspread
from oauth2client.service_account import ServiceAccountCredentials
from datetime import datetime
from typing import Dict, List, Optional
import threading
import asyncio
from telegram import Bot, Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer  
from sklearn.metrics.pairwise import cosine_similarity       
import re
import os
from dotenv import load_dotenv

# Загружаем .env локально (на Railway это не нужно)
if os.path.exists('.env'):
    load_dotenv()

# Создаем папки
os.makedirs('templates', exist_ok=True)
os.makedirs('data', exist_ok=True)

# Конфигурация по умолчанию (ИСПРАВЛЕННАЯ ВЕРСИЯ)
DEFAULT_CONFIG = {
    "giga_chat": {
        "client_id": os.environ.get("GIGACHAT_CLIENT_ID"),
        "client_secret": os.environ.get("GIGACHAT_CLIENT_SECRET")
    },  
    "telegram_bot_token": os.environ.get("TELEGRAM_BOT_TOKEN"),
    "google_drive": {
        "credentials_file": os.environ.get("GOOGLE_DRIVE_CREDENTIALS_JSON", ""),
        "spreadsheet_name": "TravelGuideData"
    },
    "prompts": {
        "embedding_prompt": "Проанализируй следующий текст и создай семантическое представление для поиска релевантной информации о путешествиях, достопримечательностях, охотничьих хозяйствах и туризме:",
        "assistant_prompt": "Ты - умный гид-путешественник. Создай персонализированный маршрут на основе предоставленной информации. Учитывай тип путешественника, предпочтения и длительность поездки."
    },
    "sources": {
        "websites": [],
        "telegram_channels": [],
        "documents": []
    }
}

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", 'dev-secret-key-change-in-production')

# Демо пользователи
USERS = {
    'admin@example.com': 'password123'
}

# Глобальные переменные
bot_is_running = True
bot_username = "aitraveslbot"
current_config = DEFAULT_CONFIG.copy()
embedding_data = []
vectorizer = None
tfidf_matrix = None

class ConfigManager:
    """Менеджер конфигурации"""
    
    @staticmethod
    def load_config():
        global current_config
        try:
            with open('data/config.json', 'r', encoding='utf-8') as f:
                current_config = json.load(f)
            print("✅ Конфигурация загружена")
        except:
            print("⚠️ Конфигурация не найдена, используется по умолчанию")
    
    @staticmethod
    def save_config():
        with open('data/config.json', 'w', encoding='utf-8') as f:
            json.dump(current_config, f, ensure_ascii=False, indent=2)
        print("✅ Конфигурация сохранена")
    
    @staticmethod
    def update_config(new_config):
        global current_config
        current_config.update(new_config)
        ConfigManager.save_config()

class GoogleDriveManager:
    """Менеджер работы с Google Drive"""
    
    def __init__(self):
        self.credentials = None
        self.client = None
        self.spreadsheet = None
    
    def authenticate(self, credentials_file):
        try:
            if not credentials_file:
                return False
                
            scope = ['https://spreadsheets.google.com/feeds', 'https://www.googleapis.com/auth/drive']
            creds = ServiceAccountCredentials.from_json_keyfile_name(credentials_file, scope)
            self.client = gspread.authorize(creds)
            print("✅ Google Drive аутентифицирован")
            return True
        except Exception as e:
            print(f"❌ Ошибка аутентификации Google Drive: {e}")
            return False
    
    def create_spreadsheet(self, name):
        try:
            self.spreadsheet = self.client.create(name)
            worksheet = self.spreadsheet.sheet1
            worksheet.append_row(['Тип', 'Заголовок', 'Содержание', 'Источник', 'Дата', 'Эмбеддинг'])
            print(f"✅ Таблица {name} создана")
            return True
        except Exception as e:
            print(f"❌ Ошибка создания таблицы: {e}")
            return False
    
    def add_data(self, data_type, title, content, source):
        try:
            worksheet = self.spreadsheet.sheet1
            embedding = "..."  # Здесь будет эмбеддинг
            worksheet.append_row([data_type, title, content, source, datetime.now().isoformat(), embedding])
            print(f"✅ Данные добавлены в таблицу")
            return True
        except Exception as e:
            print(f"❌ Ошибка добавления данных: {e}")
            return False

class AIIntegration:
    """Интеграция с AI API"""
    
    def __init__(self):
        self.giga_chat_token = None
    
    def authenticate_giga_chat(self):
        try:
            credentials = f"{current_config['giga_chat']['client_id']}:{current_config['giga_chat']['client_secret']}"
            encoded_credentials = base64.b64encode(credentials.encode()).decode()
            
            headers = {
                'Authorization': f'Basic {encoded_credentials}',
                'Content-Type': 'application/x-www-form-urlencoded',
                'Accept': 'application/json'
            }
            
            data = {'scope': 'GIGACHAT_API_PERS'}
            
            response = requests.post(
                "https://gigachat.devices.sberbank.ru/api/v1/oauth/token",
                headers=headers,
                data=data,
                verify=False
            )
            
            if response.status_code == 200:
                self.giga_chat_token = response.json()['access_token']
                print("✅ GigaChat аутентифицирован")
                return True
            return False
        except Exception as e:
            print(f"❌ Ошибка аутентификации GigaChat: {e}")
            return False
    
    def generate_text(self, prompt, context=""):
        """Генерация текста с помощью AI"""
        try:
            if not self.giga_chat_token:
                if not self.authenticate_giga_chat():
                    return "Ошибка аутентификации AI"
            
            full_prompt = f"{current_config['prompts']['assistant_prompt']}\n\nКонтекст: {context}\n\nЗапрос: {prompt}"
            
            headers = {
                'Authorization': f'Bearer {self.giga_chat_token}',
                'Content-Type': 'application/json',
                'Accept': 'application/json'
            }
            
            data = {
                "model": "GigaChat",
                "messages": [{"role": "user", "content": full_prompt}],
                "temperature": 0.7,
                "max_tokens": 2000
            }
            
            response = requests.post(
                "https://gigachat.devices.sberbank.ru/api/v1/chat/completions",
                headers=headers,
                json=data,
                verify=False,
                timeout=30
            )
            
            if response.status_code == 200:
                return response.json()['choices'][0]['message']['content']
            else:
                return f"Ошибка API: {response.status_code}"
                
        except Exception as e:
            return f"Ошибка генерации: {str(e)}"
    
    def create_embedding_prompt(self, text):
        """Создание промпта для эмбеддинга"""
        base_prompt = current_config['prompts']['embedding_prompt']
        return f"{base_prompt}\n\nТекст: {text}"

class DataProcessor:
    """Обработка данных и эмбеддинг"""
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words=['и', 'в', 'на', 'с', 'по', 'для'])
        self.tfidf_matrix = None
        self.documents = []
    
    def add_documents(self, documents):
        """Добавление документов для эмбеддинга"""
        self.documents.extend(documents)
        if len(self.documents) > 0:
            self.tfidf_matrix = self.vectorizer.fit_transform(self.documents)
    
    def find_similar(self, query, top_k=5):
        """Поиск похожих документов"""
        if self.tfidf_matrix is None:
            return []
        
        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        top_indices = similarities.argsort()[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            if similarities[idx] > 0.1:  # Порог схожести
                results.append({
                    'content': self.documents[idx],
                    'similarity': similarities[idx]
                })
        
        return results
    
    def process_web_content(self, url, content):
        """Обработка веб-контента"""
        # Упрощенная обработка - в реальности нужен парсинг
        processed = {
            'type': 'website',
            'title': url,
            'content': content[:1000],  # Ограничение длины
            'source': url,
            'timestamp': datetime.now().isoformat()
        }
        return processed

class AdvancedTravelGuide:
    """Продвинутый гид с эмбеддингом"""
    
    def __init__(self):
        self.ai = AIIntegration()
        self.data_processor = DataProcessor()
        self.google_drive = GoogleDriveManager()
        
    def initialize(self):
        """Инициализация системы"""
        # Аутентификация в Google Drive если есть credentials
        if current_config['google_drive']['credentials_file']:
            self.google_drive.authenticate(current_config['google_drive']['credentials_file'])
        
        # Загрузка существующих данных
        self._load_existing_data()
    
    def _load_existing_data(self):
        """Загрузка существующих данных для эмбеддинга"""
        # Здесь должна быть логика загрузки из Google Drive
        # Пока используем демо-данные
        demo_docs = [
            "Охотничье хозяйство Лесные угодья расположено в Московской области",
            "В Тверской области можно охотиться на медведя и кабана",
            "Сочи предлагает пляжный отдых и горнолыжные курорты",
            "Казань - столица Татарстана с богатой историей и культурой"
        ]
        self.data_processor.add_documents(demo_docs)
    
    def add_source(self, source_type, source_url, content):
        """Добавление нового источника данных"""
        processed_data = self.data_processor.process_web_content(source_url, content)
        self.data_processor.add_documents([processed_data['content']])
        
        # Сохранение в Google Drive
        if self.google_drive.client:
            self.google_drive.add_data(
                processed_data['type'],
                processed_data['title'],
                processed_data['content'],
                processed_data['source']
            )
    
    def generate_guide(self, location, user_type, preferences, days=3):
        """Генерация персонализированного гида"""
        # Поиск релевантной информации
        query = f"{location} {user_type} {preferences}"
        similar_docs = self.data_processor.find_similar(query)
        
        # Формирование контекста
        context = f"Локация: {location}\nТип путешественника: {user_type}\nПредпочтения: {preferences}\nДлительность: {days} дней\n\n"
        
        if similar_docs:
            context += "Релевантная информация:\n"
            for i, doc in enumerate(similar_docs[:3], 1):
                context += f"{i}. {doc['content'][:200]}...\n"
        
        # Генерация ответа с помощью AI
        prompt = f"Создай подробный маршрут для {user_type} в {location} на {days} дней с учетом: {preferences}"
        response = self.ai.generate_text(prompt, context)
        
        return {
            "location": location,
            "user_type": user_type,
            "days": days,
            "preferences": preferences,
            "guide": response,
            "context_used": len(similar_docs),
            "timestamp": datetime.now().isoformat()
        }

# Инициализация системы
travel_guide = AdvancedTravelGuide()

# Функции для Telegram бота
async def create_bot_application():
    """Создание приложения бота"""
    application = Application.builder().token(current_config['telegram_bot_token']).build()
    
    # Обработчики команд
    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CommandHandler("guide", guide_command))
    application.add_handler(CommandHandler("profile", profile_command))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    
    return application

async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Команда /start"""
    user = update.effective_user
    welcome_text = f"""
🤖 Добро пожаловать в Продвинутый Гид Путешествий, {user.first_name}!

Я использую AI и семантический поиск для создания персонализированных маршрутов!

🌟 **Возможности:**
• Умный поиск по базе знаний
• Персонализация для разных типов путешественников  
• Интеграция с внешними источниками
• Семантическое понимание запросов

📋 **Команды:**
/start - Начало работы
/help - Помощь
/profile - Выбрать тип путешественника  
/guide <город> - Создать маршрут

💡 **Примеры:**
"Москва для охотника на 3 дня"
"Сочи для молодежи"
"Казань для бизнесмена"

*Система использует GigaChat AI и семантический поиск*
    """
    await update.message.reply_text(welcome_text, parse_mode='Markdown')

async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Команда /help"""
    help_text = """
📖 **Продвинутый Гид - Помощь**

🧠 **Технологии:**
• GigaChat AI для генерации контента
• Семантический поиск по базе знаний
• Google Drive для хранения данных
• TF-IDF для эмбеддинга

🎯 **Команды:**
/profile <тип> - выбрать тип путешественника
/guide <город> - создать маршрут

👥 **Типы путешественников:**
охотник, турист, бизнесмен, молодежь, семья

🌐 **Администрирование:**
Для настройки системы используйте веб-интерфейс:
http://localhost:5000/admin
    """
    await update.message.reply_text(help_text, parse_mode='Markdown')

async def profile_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Команда /profile"""
    if not context.args:
        profiles_text = """
👥 **Выберите тип путешественника:**

🎯 **Охотник** - охота, хозяйства, правила
🎒 **Турист** - достопримечательности, культура  
💼 **Бизнесмен** - деловые встречи, инфраструктура
🎪 **Молодежь** - активный отдых, ночная жизнь
👨‍👩‍👧‍👦 **Семья** - семейные развлечения, парки

💡 **Использование:** /profile <тип>
        """
        await update.message.reply_text(profiles_text, parse_mode='Markdown')
        return
    
    profile = context.args[0].lower()
    valid_profiles = ['охотник', 'турист', 'бизнесмен', 'молодежь', 'семья']
    
    if profile not in valid_profiles:
        await update.message.reply_text("❌ Неверный тип профиля", parse_mode='Markdown')
        return
    
    context.user_data['profile'] = profile
    await update.message.reply_text(f"✅ Профиль установлен: {profile}", parse_mode='Markdown')

async def guide_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Команда /guide"""
    if not context.args:
        await update.message.reply_text("❌ Укажите город: /guide <город>", parse_mode='Markdown')
        return
    
    location = ' '.join(context.args)
    user_type = context.user_data.get('profile', 'турист')
    
    await update.message.reply_text(f"🧠 Создаю умный маршрут для {user_type} в {location}...", parse_mode='Markdown')
    
    try:
        guide_data = travel_guide.generate_guide(location, user_type, "стандартные рекомендации", 3)
        guide_content = guide_data.get('guide', 'Ошибка генерации')
        
        if len(guide_content) > 4000:
            parts = [guide_content[i:i+4000] for i in range(0, len(guide_content), 4000)]
            for part in parts:
                await update.message.reply_text(part, parse_mode='Markdown')
        else:
            await update.message.reply_text(guide_content, parse_mode='Markdown')
            
    except Exception as e:
        await update.message.reply_text(f"❌ Ошибка: {str(e)}")

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Обработка текстовых сообщений"""
    user_message = update.message.text
    
    if any(word in user_message.lower() for word in ['привет', 'hello', 'start']):
        await start_command(update, context)
        return
    
    # Простая обработка естественного языка
    user_type = 'турист'
    days = 3
    
    for profile in ['охотник', 'турист', 'бизнесмен', 'молодежь', 'семья']:
        if profile in user_message.lower():
            user_type = profile
            break
    
    words = user_message.split()
    for word in words:
        if word.isdigit() and 1 <= int(word) <= 14:
            days = int(word)
    
    # Извлечение локации (упрощенно)
    stop_words = ['для', 'на', 'дней', 'дня', 'в'] + ['охотник', 'турист', 'бизнесмен', 'молодежь', 'семья']
    location_words = [word for word in words if word.lower() not in stop_words]
    location = ' '.join(location_words)
    
    if location and len(location) > 1:
        context.user_data['profile'] = user_type
        await update.message.reply_text(f"🧠 Анализирую запрос: {location} для {user_type}...", parse_mode='Markdown')
        
        try:
            guide_data = travel_guide.generate_guide(location, user_type, "естественный запрос", days)
            await update.message.reply_text(guide_data['guide'], parse_mode='Markdown')
        except Exception as e:
            await update.message.reply_text(f"❌ Ошибка: {str(e)}")
    else:
        await update.message.reply_text("🗺️ Напишите например: 'Москва для охотника' или 'Сочи на 5 дней'")

def run_bot():
    """Запуск бота"""
    global bot_is_running
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        async def main():
            application = await create_bot_application()
            bot_info = await application.bot.get_me()
            
            await application.initialize()
            await application.start()
            await application.updater.start_polling(drop_pending_updates=True)
            
            bot_is_running = True
            print(f"✅ Бот запущен: @{bot_info.username}")
            
            while True:
                await asyncio.sleep(1)
                
        loop.run_until_complete(main())
    except Exception as e:
        print(f"❌ Ошибка бота: {e}")
        bot_is_running = False

# 🚀 Flask маршруты

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/admin')
def admin():
    if not session.get('authenticated'):
        return redirect('/login')
    return render_template('admin.html', config=current_config)

@app.route('/login')
def login():
    return render_template('login.html')

@app.route('/auth/login', methods=['POST'])
def auth_login():
    email = request.form.get('email')
    password = request.form.get('password')
    
    if email in USERS and USERS[email] == password:
        session['user'] = email
        session['authenticated'] = True
        return redirect('/admin')
    else:
        return render_template('login.html', error='Неверные учетные данные')

@app.route('/logout')
def logout():
    session.clear()
    return redirect('/')

# API endpoints для администрирования

@app.route('/api/config/update', methods=['POST'])
def update_config():
    if not session.get('authenticated'):
        return jsonify({"error": "Unauthorized"}), 401
    
    try:
        new_config = request.get_json()
        ConfigManager.update_config(new_config)
        
        # Реинициализация системы с новыми настройками
        travel_guide.initialize()
        
        return jsonify({"status": "success", "message": "Конфигурация обновлена"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/sources/add', methods=['POST'])
def add_source():
    if not session.get('authenticated'):
        return jsonify({"error": "Unauthorized"}), 401
    
    try:
        data = request.get_json()
        source_type = data.get('type')
        source_url = data.get('url')
        content = data.get('content', '')
        
        travel_guide.add_source(source_type, source_url, content)
        
        return jsonify({"status": "success", "message": "Источник добавлен"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/ai/test', methods=['POST'])
def test_ai():
    if not session.get('authenticated'):
        return jsonify({"error": "Unauthorized"}), 401
    
    try:
        data = request.get_json()
        prompt = data.get('prompt')
        
        result = travel_guide.ai.generate_text(prompt)
        
        return jsonify({"status": "success", "response": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/system/status')
def system_status():
    status = {
        "service": "Advanced Travel Guide System",
        "status": "running",
        "bot_status": "running" if bot_is_running else "stopped",
        "ai_connected": travel_guide.ai.giga_chat_token is not None,
        "google_drive_connected": travel_guide.google_drive.client is not None,
        "documents_loaded": len(travel_guide.data_processor.documents),
        "timestamp": datetime.now().isoformat()
    }
    return jsonify(status)

# Создание шаблонов HTML
def create_templates():
    templates = {
        'index.html': '''
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Продвинутый Гид Путешествий</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { 
            font-family: 'Arial', sans-serif; 
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh; margin: 0; padding: 2rem; color: white;
        }
        .container { max-width: 1200px; margin: 0 auto; }
        .header { text-align: center; margin-bottom: 3rem; }
        .btn { 
            background: #4CAF50; color: white; padding: 1rem 2rem; 
            border: none; border-radius: 10px; text-decoration: none;
            display: inline-block; margin: 0.5rem; cursor: pointer;
        }
        .btn:hover { background: #45a049; }
        .features { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 2rem; margin: 3rem 0; }
        .feature-card { background: rgba(255,255,255,0.1); padding: 2rem; border-radius: 15px; text-align: center; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🤖 Продвинутый Гид Путешествий</h1>
            <p>AI + Семантический поиск + Google Drive интеграция</p>
            <div style="margin-top: 2rem;">
                <a href="/admin" class="btn">🔐 Панель управления</a>
                <a href="https://t.me/aitraveslbot" class="btn" target="_blank">📲 Telegram бот</a>
            </div>
        </div>

        <div class="features">
            <div class="feature-card">
                <h3>🧠 AI Интеграция</h3>
                <p>GigaChat для умных ответов</p>
            </div>
            <div class="feature-card">
                <h3>🔍 Семантический поиск</h3>
                <p>TF-IDF эмбеддинг</p>
            </div>
            <div class="feature-card">
                <h3>☁️ Google Drive</h3>
                <p>Хранение данных в облаке</p>
            </div>
            <div class="feature-card">
                <h3>🌐 Веб-администрирование</h3>
                <p>Удобное управление</p>
            </div>
        </div>
    </div>
</body>
</html>
        ''',
        
        'login.html': '''
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Вход - Администрирование</title>
    <style>
        body { 
            font-family: 'Arial', sans-serif; 
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh; display: flex; align-items: center; justify-content: center;
        }
        .auth-card { 
            background: rgba(255,255,255,0.1); padding: 3rem; border-radius: 20px; 
            backdrop-filter: blur(15px); width: 100%; max-width: 400px;
        }
        .input-field { width: 100%; padding: 1rem; margin: 0.5rem 0; border-radius: 8px; border: 1px solid #ccc; }
        .btn { width: 100%; padding: 1rem; background: #4CAF50; color: white; border: none; border-radius: 8px; }
        .error { background: rgba(239, 68, 68, 0.2); color: #fff; padding: 0.75rem; border-radius: 8px; margin-bottom: 1rem; }
    </style>
</head>
<body>
    <div class="auth-card">
        <h1 style="color: white; text-align: center;">🔐 Вход</h1>
        
        {% if error %}
        <div class="error">{{ error }}</div>
        {% endif %}

        <form method="POST" action="/auth/login">
            <input type="email" name="email" class="input-field" placeholder="Email" value="admin@example.com" required>
            <input type="password" name="password" class="input-field" placeholder="Пароль" value="password123" required>
            <button type="submit" class="btn">Войти</button>
        </form>
    </div>
</body>
</html>
        ''',
        
        'admin.html': '''
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Панель управления - Продвинутый Гид</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { 
            font-family: 'Arial', sans-serif; 
            background: #f5f5f5; min-height: 100vh; margin: 0; padding: 0; color: #333;
        }
        .header { background: white; padding: 1rem 2rem; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
        .container { max-width: 1200px; margin: 0 auto; padding: 2rem; }
        .card { background: white; padding: 2rem; border-radius: 10px; margin: 1rem 0; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
        .btn { 
            background: #4CAF50; color: white; padding: 0.75rem 1.5rem; 
            border: none; border-radius: 5px; cursor: pointer; margin: 0.25rem;
        }
        .btn:hover { background: #45a049; }
        .form-group { margin: 1rem 0; }
        label { display: block; margin-bottom: 0.5rem; font-weight: bold; }
        input, textarea, select { 
            width: 100%; padding: 0.75rem; border: 1px solid #ddd; border-radius: 5px; 
            font-size: 1rem;
        }
        textarea { min-height: 100px; resize: vertical; }
        .tab-container { display: flex; border-bottom: 1px solid #ddd; margin-bottom: 1rem; }
        .tab { padding: 1rem 2rem; cursor: pointer; border-bottom: 3px solid transparent; }
        .tab.active { border-bottom-color: #4CAF50; font-weight: bold; }
        .tab-content { display: none; }
        .tab-content.active { display: block; }
        .status-badge { 
            display: inline-block; padding: 0.25rem 0.75rem; border-radius: 15px; 
            font-size: 0.8rem; margin: 0 0.5rem;
        }
        .status-online { background: #4CAF50; color: white; }
        .status-offline { background: #f44336; color: white; }
    </style>
</head>
<body>
    <div class="header">
        <h1>🤖 Панель управления - Продвинутый Гид</h1>
        <div>
            👤 {{ config.user }} | 
            <a href="/logout" style="color: #666; text-decoration: none;">🚪 Выйти</a>
        </div>
    </div>

    <div class="container">
        <div class="tab-container">
            <div class="tab active" onclick="switchTab('status')">📊 Статус системы</div>
            <div class="tab" onclick="switchTab('ai')">🧠 Настройки AI</div>
            <div class="tab" onclick="switchTab('sources')">🌐 Источники данных</div>
            <div class="tab" onclick="switchTab('prompts')">💬 Промпты</div>
            <div class="tab" onclick="switchTab('storage')">☁️ Хранение данных</div>
        </div>

        <!-- Статус системы -->
        <div id="status" class="tab-content active">
            <div class="card">
                <h2>📊 Статус системы</h2>
                <div id="system-status">Загрузка...</div>
            </div>
        </div>

        <!-- Настройки AI -->
        <div id="ai" class="tab-content">
            <div class="card">
                <h2>🧠 Настройки GigaChat API</h2>
                <form id="ai-config-form">
                    <div class="form-group">
                        <label>Client ID:</label>
                        <input type="text" name="giga_chat_client_id" value="{{ config.giga_chat.client_id }}">
                    </div>
                    <div class="form-group">
                        <label>Client Secret:</label>
                        <input type="password" name="giga_chat_client_secret" value="{{ config.giga_chat.client_secret }}">
                    </div>
                    <button type="submit" class="btn">💾 Сохранить настройки AI</button>
                </form>
                
                <div class="form-group" style="margin-top: 2rem;">
                    <h3>🧪 Тест AI</h3>
                    <textarea id="test-prompt" placeholder="Введите промпт для тестирования AI..."></textarea>
                    <button onclick="testAI()" class="btn">🚀 Протестировать AI</button>
                    <div id="test-result" style="margin-top: 1rem; padding: 1rem; background: #f9f9f9; border-radius: 5px; display: none;"></div>
                </div>
            </div>
        </div>

        <!-- Источники данных -->
        <div id="sources" class="tab-content">
            <div class="card">
                <h2>🌐 Управление источниками данных</h2>
                
                <div class="form-group">
                    <h3>➕ Добавить веб-сайт</h3>
                    <input type="text" id="website-url" placeholder="URL веб-сайта">
                    <textarea id="website-content" placeholder="Содержимое страницы (или оставьте пустым для авто-парсинга)"></textarea>
                    <button onclick="addSource('website')" class="btn">🌐 Добавить сайт</button>
                </div>

                <div class="form-group">
                    <h3>📢 Добавить Telegram канал</h3>
                    <input type="text" id="telegram-channel" placeholder="@username канала">
                    <button onclick="addSource('telegram')" class="btn">📢 Добавить канал</button>
                </div>

                <div class="form-group">
                    <h3>📄 Загрузить документ</h3>
                    <input type="file" id="document-upload">
                    <button onclick="addSource('document')" class="btn">📄 Загрузить документ</button>
                </div>
            </div>
        </div>

        <!-- Промпты -->
        <div id="prompts" class="tab-content">
            <div class="card">
                <h2>💬 Настройка промптов</h2>
                
                <div class="form-group">
                    <label>Промпт для эмбеддинга:</label>
                    <textarea id="embedding-prompt">{{ config.prompts.embedding_prompt }}</textarea>
                    <small>Этот промпт используется для создания семантических представлений текста</small>
                </div>

                <div class="form-group">
                    <label>Промпт для ассистента:</label>
                    <textarea id="assistant-prompt">{{ config.prompts.assistant_prompt }}</textarea>
                    <small>Этот промпт задает поведение AI-гида</small>
                </div>

                <button onclick="savePrompts()" class="btn">💾 Сохранить промпты</button>
            </div>
        </div>

        <!-- Хранение данных -->
        <div id="storage" class="tab-content">
            <div class="card">
                <h2>☁️ Настройки Google Drive</h2>
                
                <div class="form-group">
                    <label>Файл credentials JSON:</label>
                    <input type="text" id="google-credentials" value="{{ config.google_drive.credentials_file }}" placeholder="Путь к файлу credentials.json">
                </div>

                <div class="form-group">
                    <label>Название таблицы:</label>
                    <input type="text" id="spreadsheet-name" value="{{ config.google_drive.spreadsheet_name }}">
                </div>

                <button onclick="saveStorageConfig()" class="btn">💾 Сохранить настройки</button>
            </div>
        </div>
    </div>

    <script>
        function switchTab(tabName) {
            // Скрыть все вкладки
            document.querySelectorAll('.tab-content').forEach(tab => {
                tab.classList.remove('active');
            });
            document.querySelectorAll('.tab').forEach(tab => {
                tab.classList.remove('active');
            });
            
            // Показать выбранную вкладку
            document.getElementById(tabName).classList.add('active');
            event.target.classList.add('active');
        }

        // Загрузка статуса системы
        async function loadSystemStatus() {
            const response = await fetch('/api/system/status');
            const data = await response.json();
            
            let statusHtml = `
                <p><strong>Бот Telegram:</strong> 
                    <span class="status-badge ${data.bot_status === 'running' ? 'status-online' : 'status-offline'}">
                        ${data.bot_status}
                    </span>
                </p>
                <p><strong>AI подключение:</strong> 
                    <span class="status-badge ${data.ai_connected ? 'status-online' : 'status-offline'}">
                        ${data.ai_connected ? 'Online' : 'Offline'}
                    </span>
                </p>
                <p><strong>Google Drive:</strong> 
                    <span class="status-badge ${data.google_drive_connected ? 'status-online' : 'status-offline'}">
                        ${data.google_drive_connected ? 'Connected' : 'Disconnected'}
                    </span>
                </p>
                <p><strong>Документов в базе:</strong> ${data.documents_loaded}</p>
                <p><strong>Время сервера:</strong> ${new Date(data.timestamp).toLocaleString()}</p>
            `;
            
            document.getElementById('system-status').innerHTML = statusHtml;
        }

        // Тестирование AI
        async function testAI() {
            const prompt = document.getElementById('test-prompt').value;
            if (!prompt) return;
            
            const resultDiv = document.getElementById('test-result');
            resultDiv.style.display = 'block';
            resultDiv.innerHTML = '🔄 Тестирование...';
            
            const response = await fetch('/api/ai/test', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({prompt: prompt})
            });
            
            const data = await response.json();
            resultDiv.innerHTML = `<strong>Результат:</strong><br>${data.response}`;
        }

        // Сохранение промптов
        async function savePrompts() {
            const config = {
                prompts: {
                    embedding_prompt: document.getElementById('embedding-prompt').value,
                    assistant_prompt: document.getElementById('assistant-prompt').value
                }
            };
            
            await fetch('/api/config/update', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify(config)
            });
            
            alert('Промпты сохранены!');
        }

        // Загрузка при старте
        loadSystemStatus();
        setInterval(loadSystemStatus, 10000); // Обновлять каждые 10 секунд
    </script>
</body>
</html>
        '''
    }
    
    for filename, content in templates.items():
        with open(f'templates/{filename}', 'w', encoding='utf-8') as f:
            f.write(content)

if __name__ == '__main__':
    # Загрузка конфигурации
    ConfigManager.load_config()
    
    # Инициализация системы
    travel_guide.initialize()
    
    # Создание шаблонов
    create_templates()

    print("=" * 60)
    print("🚀 ПРОДВИНУТЫЙ ГИД ПУТЕШЕСТВИЙ - AI СИСТЕМА")
    print("=" * 60)
    print("✅ Многокомпонентная архитектура")
    print("✅ Интеграция с GigaChat AI")
    print("✅ Семантический поиск (TF-IDF)")
    print("✅ Google Drive интеграция")
    print("✅ Веб-интерфейс администрирования")
    print("✅ Контекстные промпты")
    print("🔗 Bot URL: https://t.me/aitraveslbot")
    print("🌐 Admin URL: http://localhost:5000/admin")
    print("=" * 60)
    
    # Запуск бота
    def start_bot():
        run_bot()
    
    bot_thread = threading.Thread(target=start_bot, daemon=True)
    bot_thread.start()
    
    # Запуск веб-сервера
    app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False)