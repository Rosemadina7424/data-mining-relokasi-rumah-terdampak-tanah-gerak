import os
import io
import csv
from flask import Flask, render_template, request, redirect, url_for, session, flash, send_from_directory
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from sklearn.tree import DecisionTreeClassifier, export_graphviz
from flask_moment import Moment 
import pandas as pd
import graphviz 
import base64
from sklearn.model_selection import train_test_split 
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from dotenv import load_dotenv

from imblearn.over_sampling import SMOTE
from collections import Counter

load_dotenv()

class Config:
    SQLALCHEMY_DATABASE_URI = os.environ.get('DATABASE_URL')
    if SQLALCHEMY_DATABASE_URI is None:
        SQLALCHEMY_DATABASE_URI = 'sqlite:///site.db'
        print("Menggunakan SQLite untuk pengembangan lokal. Pastikan DATABASE_URL diatur di .env atau Railway.")
    else:
        print(f"Menggunakan PostgreSQL dari DATABASE_URL: {SQLALCHEMY_DATABASE_URI}")

    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SECRET_KEY = os.environ.get('SECRET_KEY', 'your_very_secret_key_here_fallback') 
    UPLOAD_FOLDER = 'uploads'

app = Flask(__name__)
moment = app
app.config.from_object(Config)
db = SQLAlchemy(app)

if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])

class Admin(db.Model):
    __tablename__ = 'tb_admin'
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password = db.Column(db.String(120), nullable=False)

class Atribut(db.Model):
    __tablename__ = 'tb_atribut'
    id = db.Column(db.Integer, primary_key=True)
    nama = db.Column(db.String(100), nullable=False, unique=True)
    nilai_atributs = db.relationship('NilaiAtribut', backref='atribut', lazy=True, cascade="all, delete-orphan")

class NilaiAtribut(db.Model):
    __tablename__ = 'tb_nilai_atribut'
    id = db.Column(db.Integer, primary_key=True)
    id_atribut = db.Column(db.Integer, db.ForeignKey('tb_atribut.id'), nullable=False)
    nilai = db.Column(db.String(100), nullable=False)

class Dataset(db.Model):
    __tablename__ = 'tb_dataset'
    id = db.Column(db.Integer, primary_key=True)
    jenis_bencana = db.Column(db.String(50), nullable=False)
    kecamatan = db.Column(db.String(50), nullable=False)
    desa = db.Column(db.String(50), nullable=False)
    dukuh = db.Column(db.String(50), nullable=False) 
    nama_kk = db.Column(db.String(100), nullable=False)
    status_kepemilikan_rumah = db.Column(db.String(50), nullable=False)
    kondisi_atap = db.Column(db.String(50), nullable=False)
    kondisi_kolom_balok = db.Column(db.String(50), nullable=False)
    kondisi_plesteran = db.Column(db.String(50), nullable=False)
    kondisi_lantai = db.Column(db.String(50), nullable=False)
    kondisi_pintu_jendela = db.Column(db.String(50), nullable=False)
    kondisi_instalasi_listrik = db.Column(db.String(50), nullable=False)
    kondisi_struktur_bangunan = db.Column(db.String(50), nullable=False)
    relokasi = db.Column(db.String(10), nullable=False)

with app.app_context():
    db.create_all()
    if not Admin.query.filter_by(username='admin').first():
        hashed_password = generate_password_hash('admin')
        admin_user = Admin(username='admin', password=hashed_password)
        db.session.add(admin_user)
        db.session.commit()
        print("Admin default 'admin' dengan password 'admin' telah ditambahkan.")

    default_nama_kk_values = ['DN', 'KD', 'WT', 'RD', 'AS', 'RT', 'TR', 'JS', 'AD']

    if not Atribut.query.filter_by(nama='DUKUH').first():
        dukuh_attr = Atribut(nama='DUKUH')
        db.session.add(dukuh_attr)
        db.session.flush()
        default_dukuh_values = ['Limbangan', 'Karanganyar', 'Kedungwuni', 'Kalijambe', 'Asdin', 'Babakan', 'Karangsengon', 'Karangpoh', 'Nyakokot', 'Tambakan', 'Pawangunan', 'Tarik Kembing', 'Karang Anyar', 'Karanggondang', 'Pengasinan', 'Bojongsari']
        for val in default_dukuh_values:
            db.session.add(NilaiAtribut(id_atribut=dukuh_attr.id, nilai=val))
        db.session.commit()
        print("Atribut 'DUKUH' dan nilai defaultnya telah ditambahkan.")

    if not Atribut.query.filter_by(nama='NAMA_KEPALA_KELUARGA').first():
        nama_kk_attr = Atribut(nama='NAMA_KEPALA_KELUARGA')
        db.session.add(nama_kk_attr)
        db.session.flush()
        for val in default_nama_kk_values:
            db.session.add(NilaiAtribut(id_atribut=nama_kk_attr.id, nilai=val))
        db.session.commit()
        print("Atribut 'NAMA_KEPALA_KELUARGA' dan nilai defaultnya telah ditambahkan.")

    if not Atribut.query.filter_by(nama='JENIS_BENCANA').first():
        attrs_data = {
            'JENIS_BENCANA': ['Tanah Gerak'],
            'KECAMATAN': ['Bantarkawung', 'Sirampog'],
            'DESA': ['Cinanas', 'Banjarsari', 'Sridadi'],
            'STATUS_KEPEMILIKAN_RUMAH': ['Hak Milik', 'Sewa'],
            'KONDISI_ATAP': ['Rusak Berat', 'Rusak Sedang', 'Rusak Ringan'],
            'KONDISI_KOLOM_BALOK': ['Rusak Berat', 'Rusak Sedang', 'Rusak Ringan'],
            'KONDISI_PLESTERAN': ['Rusak Berat', 'Rusak Sedang', 'Rusak Ringan'],
            'KONDISI_LANTAI': ['Rusak Berat', 'Rusak Sedang', 'Rusak Ringan'],
            'KONDISI_PINTU_JENDELA': ['Rusak Berat', 'Rusak Sedang', 'Rusak Ringan'],
            'KONDISI_INSTALASI_LISTRIK': ['Rusak Berat', 'Rusak Sedang', 'Rusak Ringan'],
            'KONDISI_STRUKTUR_BANGUNAN': ['Rusak Berat', 'Rusak Sedang', 'Rusak Ringan']
        }
        for attr_name, values in attrs_data.items():
            existing_attr = Atribut.query.filter_by(nama=attr_name).first()
            if not existing_attr:
                attr = Atribut(nama=attr_name)
                db.session.add(attr)
                db.session.flush() 
                for val in values:
                    db.session.add(NilaiAtribut(id_atribut=attr.id, nilai=val))
        db.session.commit()
        print("Atribut dan nilai atribut default lainnya telah ditambahkan.")
    
    if not Dataset.query.first():
        default_dataset = [
            {'jenis_bencana': 'Tanah Gerak', 'kecamatan': 'Bantarkawung', 'desa': 'Cinanas', 'dukuh': 'Limbangan', 'nama_kk': 'DN', 'status_kepemilikan_rumah': 'Hak Milik', 'kondisi_atap': 'Rusak Sedang', 'kondisi_kolom_balok': 'Rusak Sedang', 'kondisi_plesteran': 'Rusak Ringan', 'kondisi_lantai': 'Rusak Sedang', 'kondisi_pintu_jendela': 'Rusak Sedang', 'kondisi_instalasi_listrik': 'Rusak Ringan', 'kondisi_struktur_bangunan': 'Rusak Sedang', 'relokasi': 'Tidak'},
            {'jenis_bencana': 'Tanah Gerak', 'kecamatan': 'Bantarkawung', 'desa': 'Cinanas', 'dukuh': 'Karanganyar', 'nama_kk': 'KD', 'status_kepemilikan_rumah': 'Hak Milik', 'kondisi_atap': 'Rusak Sedang', 'kondisi_kolom_balok': 'Rusak Ringan', 'kondisi_plesteran': 'Rusak Sedang', 'kondisi_lantai': 'Rusak Sedang', 'kondisi_pintu_jendela': 'Rusak Sedang', 'kondisi_instalasi_listrik': 'Rusak Sedang', 'kondisi_struktur_bangunan': 'Rusak Ringan', 'relokasi': 'Tidak'},
            {'jenis_bencana': 'Tanah Gerak', 'kecamatan': 'Bantarkawung', 'desa': 'Cinanas', 'dukuh': 'Nyakokot', 'nama_kk': 'WT', 'status_kepemilikan_rumah': 'Hak Milik', 'kondisi_atap': 'Rusak Ringan', 'kondisi_kolom_balok': 'Rusak Ringan', 'kondisi_plesteran': 'Rusak Sedang', 'kondisi_lantai': 'Rusak Ringan', 'kondisi_pintu_jendela': 'Rusak Ringan', 'kondisi_instalasi_listrik': 'Rusak Ringan', 'kondisi_struktur_bangunan': 'Rusak Ringan', 'relokasi': 'Tidak'},
            {'jenis_bencana': 'Tanah Gerak', 'kecamatan': 'Bantarkawung', 'desa': 'Cinanas', 'dukuh': 'Limbangan', 'nama_kk': 'RD', 'status_kepemilikan_rumah': 'Hak Milik', 'kondisi_atap': 'Rusak Sedang', 'kondisi_kolom_balok': 'Rusak Ringan', 'kondisi_plesteran': 'Rusak Sedang', 'kondisi_lantai': 'Rusak Sedang', 'kondisi_pintu_jendela': 'Rusak Ringan', 'kondisi_instalasi_listrik': 'Rusak Sedang', 'kondisi_struktur_bangunan': 'Rusak Ringan', 'relokasi': 'Tidak'},
            {'jenis_bencana': 'Tanah Gerak', 'kecamatan': 'Bantarkawung', 'desa': 'Cinanas', 'dukuh': 'Karanganyar', 'nama_kk': 'AS', 'status_kepemilikan_rumah': 'Hak Milik', 'kondisi_atap': 'Rusak Berat', 'kondisi_kolom_balok': 'Rusak Berat', 'kondisi_plesteran': 'Rusak Berat', 'kondisi_lantai': 'Rusak Berat', 'kondisi_pintu_jendela': 'Rusak Berat', 'kondisi_instalasi_listrik': 'Rusak Berat', 'kondisi_struktur_bangunan': 'Rusak Berat', 'relokasi': 'Ya'},
            {'jenis_bencana': 'Tanah Gerak', 'kecamatan': 'Bantarkawung', 'desa': 'Cinanas', 'dukuh': 'Kedungwuni', 'nama_kk': 'RT', 'status_kepemilikan_rumah': 'Hak Milik', 'kondisi_atap': 'Rusak Ringan', 'kondisi_kolom_balok': 'Rusak Ringan', 'kondisi_plesteran': 'Rusak Ringan', 'kondisi_lantai': 'Rusak Ringan', 'kondisi_pintu_jendela': 'Rusak Ringan', 'kondisi_instalasi_listrik': 'Rusak Sedang', 'kondisi_struktur_bangunan': 'Rusak Ringan', 'relokasi': 'Tidak'},
            {'jenis_bencana': 'Tanah Gerak', 'kecamatan': 'Bantarkawung', 'desa': 'Cinanas', 'dukuh': 'Tarik Kembing', 'nama_kk': 'RT', 'status_kepemilikan_rumah': 'Hak Milik', 'kondisi_atap': 'Rusak Ringan', 'kondisi_kolom_balok': 'Rusak Ringan', 'kondisi_plesteran': 'Rusak Ringan', 'kondisi_lantai': 'Rusak Ringan', 'kondisi_pintu_jendela': 'Rusak Ringan', 'kondisi_instalasi_listrik': 'Rusak Sedang', 'kondisi_struktur_bangunan': 'Rusak Ringan', 'relokasi': 'Tidak'},
            {'jenis_bencana': 'Tanah Gerak', 'kecamatan': 'Bantarkawung', 'desa': 'Cinanas', 'dukuh': 'Limbangan', 'nama_kk': 'TR', 'status_kepemilikan_rumah': 'Hak Milik', 'kondisi_atap': 'Rusak Ringan', 'kondisi_kolom_balok': 'Rusak Sedang', 'kondisi_plesteran': 'Rusak Ringan', 'kondisi_lantai': 'Rusak Sedang', 'kondisi_pintu_jendela': 'Rusak Ringan', 'kondisi_instalasi_listrik': 'Rusak Ringan', 'kondisi_struktur_bangunan': 'Rusak Sedang', 'relokasi': 'Tidak'},
        ]
        for row in default_dataset:
            db.session.add(Dataset(**row))
        db.session.commit()
        print("Dataset default baru telah ditambahkan.")


    # --- Fungsi Pembantu ---
    def login_required(f):
        """Decorator untuk memastikan pengguna sudah login."""
        from functools import wraps
        @wraps(f)
        def decorated_function(*args, **kwargs):
            if 'logged_in' not in session:
                flash('Anda harus login untuk mengakses halaman ini.', 'warning')
                return redirect(url_for('login'))
            return f(*args, **kwargs)
        return decorated_function

    def get_c45_model_and_partition_data():
        """Mengambil data dari database, melatih model C4.5, dan mengembalikan model, fitur, akurasi, metrik, dan data partisi."""
        data = Dataset.query.all()
        if not data:
            print("DEBUG: Dataset.query.all() mengembalikan data kosong.") # Debugging
            return None, None, None, None, None, None, None, None, "Tidak ada data untuk melatih model. Silakan tambahkan dataset."

        # Konversi data ke Pandas DataFrame
        df = pd.DataFrame([{c.name: getattr(d, c.name) for c in d.__table__.columns} for d in data])
        # Hapus kolom ID dan nama_kk (nama_kk tidak digunakan sebagai fitur prediksi)
        df = df.drop(columns=['id', 'nama_kk'], errors='ignore') 

        # Identifikasi fitur (X) dan target (y)
        features = [
            'jenis_bencana', 'kecamatan', 'desa', 'dukuh',
            'status_kepemilikan_rumah', 'kondisi_atap', 'kondisi_kolom_balok',
            'kondisi_plesteran', 'kondisi_lantai', 'kondisi_pintu_jendela',
            'kondisi_instalasi_listrik', 'kondisi_struktur_bangunan'
        ]
        target = 'relokasi'

        if not all(col in df.columns for col in features + [target]):
            missing_cols = [col for col in features + [target] if col not in df.columns]
            print(f"DEBUG: Kolom dataset tidak lengkap: {missing_cols}") # Debugging
            return None, None, None, None, None, None, None, None, f"Kolom dataset tidak lengkap untuk melatih model C4.5. Kolom hilang: {', '.join(missing_cols)}. Pastikan semua atribut yang diperlukan ada."

        # --- Tangani string kosong di kolom target sebelum standardisasi dan pemetaan ---
        df[target] = df[target].replace(r'^\s*$', pd.NA, regex=True) 
        if df[target].isnull().any():
            mode_value = df[target].mode()[0]
            df[target].fillna(mode_value, inplace=True)
            print(f"DEBUG: String kosong/NaN di kolom target '{target}' diisi dengan mode: '{mode_value}'") # Debugging
        
        # --- Standarkan nilai di kolom target sebelum pemetaan ---
        df[target] = df[target].astype(str).str.strip().str.capitalize()
        print(f"DEBUG: Nilai kolom target '{target}' setelah standardisasi: {df[target].unique()}") # Debugging

        # One-Hot Encoding untuk fitur kategorikal
        X = pd.get_dummies(df[features])
        
        # --- Konversi semua kolom X ke tipe numerik (integer) secara eksplisit ---
        for col in X.columns:
            if X[col].dtype == 'bool':
                X[col] = X[col].astype(int)

        y = df[target]

        if X.empty or y.empty:
            print("DEBUG: Data tidak cukup untuk pelatihan setelah encoding atau penanganan NaN (X atau y kosong).") # Debugging
            return None, None, None, None, None, None, None, None, "Data tidak cukup untuk pelatihan setelah encoding atau setelah penanganan NaN."

        # Konversi y ke numerik sebelum SMOTE
        try:
            y_numeric = y.map({'Ya': 1, 'Tidak': 0})
            if y_numeric.isnull().any():
                invalid_values = y[y_numeric.isnull()].unique()
                print(f"DEBUG: Kolom target 'relokasi' mengandung nilai tidak valid: {invalid_values}") # Debugging
                return None, None, None, None, None, None, None, None, f"Kolom target 'relokasi' mengandung nilai tidak valid setelah penanganan NaN. Nilai tidak valid: {invalid_values}. Harap pastikan hanya 'Ya' atau 'Tidak'."
        except Exception as e:
            print(f"DEBUG: Gagal mengonversi target ke numerik: {e}") # Debugging
            return None, None, None, None, None, None, None, None, f"Gagal mengonversi target ke numerik: {e}. Pastikan kolom 'relokasi' hanya berisi 'Ya' atau 'Tidak'."

        print(f"DEBUG: Distribusi kelas y_numeric sebelum SMOTE: {Counter(y_numeric)}") # Debugging

        try:
            sm = SMOTE(random_state=42)
            X_resampled, y_resampled = sm.fit_resample(X, y_numeric)
        except ValueError as e:
            print(f"DEBUG: Gagal menerapkan SMOTE (ValueError): {e}") # Debugging
            return None, None, None, None, None, None, None, None, f"Gagal menerapkan SMOTE: {e}. Pastikan ada cukup sampel di kedua kelas."
        except Exception as e:
            print(f"DEBUG: Terjadi kesalahan tak terduga saat menerapkan SMOTE: {e}") # Debugging
            return None, None, None, None, None, None, None, None, f"Terjadi kesalahan tak terduga saat menerapkan SMOTE: {e}"
        
        print(f"DEBUG: Distribusi kelas setelah SMOTE: {Counter(y_resampled)}") # Debugging

        # Split data hasil resampling menjadi training dan testing set
        X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.3, random_state=42, stratify=y_resampled)

        model = DecisionTreeClassifier(criterion='entropy', random_state=42, class_weight='balanced')
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
        recall = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
        f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
        conf_matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])

        # Hitung jumlah untuk partisi data
        total_ya_before_smote = (y_numeric == 1).sum()
        total_tidak_before_smote = (y_numeric == 0).sum()
        train_ya = (y_train == 1).sum()
        train_tidak = (y_train == 0).sum()
        test_ya = (y_test == 1).sum()
        test_tidak = (y_test == 0).sum()

        partition_data = {
            'total_ya': total_ya_before_smote, # Total data 'Ya' sebelum SMOTE
            'total_tidak': total_tidak_before_smote, # Total data 'Tidak' sebelum SMOTE
            'train_ya': train_ya,
            'train_tidak': train_tidak,
            'test_ya': test_ya,
            'test_tidak': test_tidak
        }

        print(f"DEBUG: partition_data sebelum return: {partition_data}") # Debugging
        

        return model, X.columns.tolist(), accuracy, precision, recall, f1, conf_matrix, partition_data, None


    # --- Rute Aplikasi ---

    @app.route('/')
    def landing_page(): 
        if 'logged_in' in session:
            return redirect(url_for('dashboard'))
        return render_template('landing_page.html')

    @app.route('/login', methods=['GET', 'POST'])
    def login():
        if 'logged_in' in session:
            return redirect(url_for('dashboard'))

        if request.method == 'POST':
            username = request.form['username']
            password = request.form['password']
            admin = Admin.query.filter_by(username=username).first()
            if admin and check_password_hash(admin.password, password):
                session['logged_in'] = True
                flash('Login berhasil!', 'success')
                return redirect(url_for('dashboard'))
            else:
                flash('Username atau password salah.', 'danger')
        return render_template('login.html')

    @app.route('/dashboard')
    @login_required
    def dashboard():
        return render_template('dashboard.html')

    @app.route('/logout')
    def logout(): 
        session.pop('logged_in', None)
        flash('Anda telah logout.', 'info')
        return redirect(url_for('landing_page')) 

    # --- Rute Atribut ---
    @app.route('/attributes')
    @login_required
    def attributes():
        all_attributes = Atribut.query.all()
        return render_template('attributes.html', attributes=all_attributes)

    @app.route('/attributes/add', methods=['GET', 'POST'])
    @login_required
    def add_attribute():
        if request.method == 'POST':
            nama = request.form['nama']
            if Atribut.query.filter_by(nama=nama).first():
                flash('Atribut dengan nama ini sudah ada.', 'danger')
            else:
                new_attr = Atribut(nama=nama)
                db.session.add(new_attr)
                db.session.commit()
                flash('Atribut berhasil ditambahkan!', 'success')
                return redirect(url_for('attributes'))
        return render_template('add_attribute.html')

    @app.route('/attributes/edit/<int:id>', methods=['GET', 'POST'])
    @login_required
    def edit_attribute(id):
        attribute = Atribut.query.get_or_404(id)
        if request.method == 'POST':
            nama_baru = request.form['nama']
            if Atribut.query.filter(Atribut.nama == nama_baru, Atribut.id != id).first():
                flash('Atribut dengan nama ini sudah ada.', 'danger')
            else:
                attribute.nama = nama_baru
                db.session.commit()
                flash('Atribut berhasil diperbarui!', 'success')
                return redirect(url_for('attributes'))
        return render_template('edit_attribute.html', attribute=attribute)

    @app.route('/attributes/delete/<int:id>', methods=['POST'])
    @login_required
    def delete_attribute(id):
        attribute = Atribut.query.get_or_404(id)
        db.session.delete(attribute)
        db.session.commit()
        flash('Atribut berhasil dihapus!', 'success')
        return redirect(url_for('attributes'))

    # --- Rute Nilai Atribut ---
    @app.route('/attribute_values')
    @login_required
    def attribute_values():
        all_attribute_values = db.session.query(NilaiAtribut, Atribut).join(Atribut).all()
        return render_template('attribute_values.html', attribute_values=all_attribute_values)

    @app.route('/attribute_values/add', methods=['GET', 'POST'])
    @login_required
    def add_attribute_value():
        attributes = Atribut.query.all()
        if request.method == 'POST':
            id_atribut = request.form['id_atribut']
            nilai = request.form['nilai']
            if NilaiAtribut.query.filter_by(id_atribut=id_atribut, nilai=nilai).first():
                flash('Nilai atribut ini sudah ada untuk atribut yang dipilih.', 'danger')
            else:
                new_val = NilaiAtribut(id_atribut=id_atribut, nilai=nilai)
                db.session.add(new_val)
                db.session.commit()
                flash('Nilai atribut berhasil ditambahkan!', 'success')
                return redirect(url_for('attribute_values'))
        return render_template('add_attribute_value.html', attributes=attributes)

    @app.route('/attribute_values/edit/<int:id>', methods=['GET', 'POST'])
    @login_required
    def edit_attribute_value(id):
        value = NilaiAtribut.query.get_or_404(id)
        attributes = Atribut.query.all()
        if request.method == 'POST':
            id_atribut_baru = request.form['id_atribut']
            nilai_baru = request.form['nilai']
            if NilaiAtribut.query.filter(NilaiAtribut.id_atribut == id_atribut_baru, NilaiAtribut.nilai == nilai_baru, NilaiAtribut.id != id).first():
                flash('Nilai atribut ini sudah ada untuk atribut yang dipilih.', 'danger')
            else:
                value.id_atribut = id_atribut_baru
                value.nilai = nilai_baru
                db.session.commit()
                flash('Nilai atribut berhasil diperbarui!', 'success')
                return redirect(url_for('attribute_values'))
        return render_template('edit_attribute_value.html', value=value, attributes=attributes)

    @app.route('/attribute_values/delete/<int:id>', methods=['POST'])
    @login_required
    def delete_attribute_value(id):
        value = NilaiAtribut.query.get_or_404(id)
        db.session.delete(value)
        db.session.commit()
        flash('Nilai atribut berhasil dihapus!', 'success')
        return redirect(url_for('attribute_values'))

    # --- Rute Dataset ---
    @app.route('/dataset')
    @login_required
    def dataset():
        all_dataset = Dataset.query.all()
        return render_template('dataset.html', dataset=all_dataset)

    @app.route('/dataset/add', methods=['GET', 'POST'])
    @login_required
    def add_dataset():
        jenis_bencana_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'JENIS_BENCANA').all()]
        kecamatan_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'KECAMATAN').all()]
        desa_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'DESA').all()]
        dukuh_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'DUKUH').all()] 
        nama_kk_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'NAMA_KEPALA_KELUARGA').all()]
        status_kepemilikan_rumah_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'STATUS_KEPEMILIKAN_RUMAH').all()]
        kondisi_atap_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'KONDISI_ATAP').all()]
        kondisi_kolom_balok_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'KONDISI_KOLOM_BALOK').all()]
        kondisi_plesteran_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'KONDISI_PLESTERAN').all()]
        kondisi_lantai_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'KONDISI_LANTAI').all()]
        kondisi_pintu_jendela_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'KONDISI_PINTU_JENDELA').all()]
        kondisi_instalasi_listrik_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'KONDISI_INSTALASI_LISTRIK').all()]
        kondisi_struktur_bangunan_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'KONDISI_STRUKTUR_BANGUNAN').all()]
        relokasi_values = ['Ya', 'Tidak']

        if request.method == 'POST':
            new_entry = Dataset(
                jenis_bencana=request.form['jenis_bencana'],
                kecamatan=request.form['kecamatan'],
                desa=request.form['desa'],
                dukuh=request.form['dukuh'], 
                nama_kk=request.form['nama_kk'],
                status_kepemilikan_rumah=request.form['status_kepemilikan_rumah'],
                kondisi_atap=request.form['kondisi_atap'],
                kondisi_kolom_balok=request.form['kondisi_kolom_balok'],
                kondisi_plesteran=request.form['kondisi_plesteran'],
                kondisi_lantai=request.form['kondisi_lantai'],
                kondisi_pintu_jendela=request.form['kondisi_pintu_jendela'],
                kondisi_instalasi_listrik=request.form['kondisi_instalasi_listrik'],
                kondisi_struktur_bangunan=request.form['kondisi_struktur_bangunan'],
                relokasi=request.form['relokasi']
            )
            db.session.add(new_entry)
            db.session.commit()
            flash('Data dataset berhasil ditambahkan!', 'success')
            return redirect(url_for('dataset'))
        return render_template('add_dataset.html',
                               jenis_bencana_values=jenis_bencana_values,
                               kecamatan_values=kecamatan_values,
                               desa_values=desa_values,
                               dukuh_values=dukuh_values, 
                               nama_kk_values=nama_kk_values,
                               status_kepemilikan_rumah_values=status_kepemilikan_rumah_values,
                               kondisi_atap_values=kondisi_atap_values,
                               kondisi_kolom_balok_values=kondisi_kolom_balok_values,
                               kondisi_plesteran_values=kondisi_plesteran_values,
                               kondisi_lantai_values=kondisi_lantai_values,
                               kondisi_pintu_jendela_values=kondisi_pintu_jendela_values,
                               kondisi_instalasi_listrik_values=kondisi_instalasi_listrik_values,
                               kondisi_struktur_bangunan_values=kondisi_struktur_bangunan_values,
                               relokasi_values=relokasi_values)

    @app.route('/dataset/edit/<int:id>', methods=['GET', 'POST'])
    @login_required
    def edit_dataset(id):
        data_entry = Dataset.query.get_or_404(id)
        jenis_bencana_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'JENIS_BENCANA').all()]
        kecamatan_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'KECAMATAN').all()]
        desa_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'DESA').all()]
        dukuh_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'DUKUH').all()] 
        nama_kk_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'NAMA_KEPALA_KELUARGA').all()]
        status_kepemilikan_rumah_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'STATUS_KEPEMILIKAN_RUMAH').all()]
        kondisi_atap_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'KONDISI_ATAP').all()]
        kondisi_kolom_balok_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'KONDISI_KOLOM_BALOK').all()]
        kondisi_plesteran_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'KONDISI_PLESTERAN').all()]
        kondisi_lantai_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'KONDISI_LANTAI').all()]
        kondisi_pintu_jendela_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'KONDISI_PINTU_JENDELA').all()]
        kondisi_instalasi_listrik_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'KONDISI_INSTALASI_LISTRIK').all()]
        kondisi_struktur_bangunan_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'KONDISI_STRUKTUR_BANGUNAN').all()]
        relokasi_values = ['Ya', 'Tidak']

        if request.method == 'POST':
            data_entry.jenis_bencana = request.form['jenis_bencana']
            data_entry.kecamatan = request.form['kecamatan']
            data_entry.desa = request.form['desa']
            data_entry.dukuh = request.form['dukuh'] 
            data_entry.nama_kk = request.form['nama_kk']
            data_entry.status_kepemilikan_rumah = request.form['status_kepemilikan_rumah']
            data_entry.kondisi_atap = request.form['kondisi_atap']
            data_entry.kondisi_kolom_balok = request.form['kondisi_kolom_balok']
            data_entry.kondisi_plesteran = request.form['kondisi_plesteran']
            data_entry.kondisi_lantai = request.form['kondisi_lantai']
            data_entry.kondisi_pintu_jendela = request.form['kondisi_pintu_jendela']
            data_entry.kondisi_instalasi_listrik = request.form['kondisi_instalasi_listrik']
            data_entry.kondisi_struktur_bangunan = request.form['kondisi_struktur_bangunan']
            data_entry.relokasi = request.form['relokasi']
            db.session.commit()
            flash('Data dataset berhasil diperbarui!', 'success')
            return redirect(url_for('dataset'))
        return render_template('edit_dataset.html',
                               data=data_entry,
                               jenis_bencana_values=jenis_bencana_values,
                               kecamatan_values=kecamatan_values,
                               desa_values=desa_values,
                               dukuh_values=dukuh_values, 
                               nama_kk_values=nama_kk_values,
                               status_kepemilikan_rumah_values=status_kepemilikan_rumah_values,
                               kondisi_atap_values=kondisi_atap_values,
                               kondisi_kolom_balok_values=kondisi_kolom_balok_values,
                               kondisi_plesteran_values=kondisi_plesteran_values,
                               kondisi_lantai_values=kondisi_lantai_values,
                               kondisi_pintu_jendela_values=kondisi_pintu_jendela_values,
                               kondisi_instalasi_listrik_values=kondisi_instalasi_listrik_values,
                               kondisi_struktur_bangunan_values=kondisi_struktur_bangunan_values,
                               relokasi_values=relokasi_values)

    @app.route('/dataset/delete/<int:id>', methods=['POST'])
    @login_required
    def delete_dataset(id):
        data_entry = Dataset.query.get_or_404(id)
        db.session.delete(data_entry)
        db.session.commit()
        flash('Data dataset berhasil dihapus!', 'success')
        return redirect(url_for('dataset'))

    @app.route('/dataset/delete_all', methods=['POST']) 
    @login_required
    def delete_all_dataset():
        try:
            num_rows_deleted = db.session.query(Dataset).delete()
            db.session.commit()
            flash(f'{num_rows_deleted} data dataset berhasil dihapus semua!', 'success')
        except Exception as e:
            db.session.rollback()
            flash(f'Gagal menghapus semua data dataset. Error: {e}', 'danger')
        return redirect(url_for('dataset'))

    @app.route('/dataset/import_csv', methods=['GET', 'POST'])
    @login_required
    def import_csv():
        if request.method == 'POST':
            if 'file' not in request.files:
                flash('Tidak ada bagian file.', 'danger')
                return redirect(request.url)
            file = request.files['file']
            if file.filename == '':
                flash('Tidak ada file yang dipilih.', 'danger')
                return redirect(request.url)
            if file and file.filename.endswith('.csv'):
                stream = io.StringIO(file.stream.read().decode("UTF8"), newline=None)
                csv_input = csv.reader(stream)
                header = [h.strip().lower() for h in next(csv_input)] 
                
                expected_headers = [
                    'jenis bencana', 'kecamatan', 'desa', 'dukuh', 'nama kk', 
                    'status kepemilikan rumah',
                    'kondisi atap', 'kondisi kolom/balok', 'kondisi plesteran',
                    'kondisi lantai', 'kondisi pintu/jendela',
                    'kondisi instalasi listrik', 'kondisi struktur bangunan',
                    'relokasi'
                ]
                
                header_mapping = {
                    'jenis bencana': 'jenis_bencana',
                    'kecamatan': 'kecamatan',
                    'desa': 'desa',
                    'dukuh': 'dukuh', 
                    'nama kk': 'nama_kk',
                    'status kepemilikan rumah': 'status_kepemilikan_rumah',
                    'kondisi atap': 'kondisi_atap',
                    'kondisi kolom/balok': 'kondisi_kolom_balok',
                    'kondisi plesteran': 'kondisi_plesteran',
                    'kondisi lantai': 'kondisi_lantai',
                    'kondisi pintu/jendela': 'kondisi_pintu_jendela',
                    'kondisi instalasi listrik': 'kondisi_instalasi_listrik',
                    'kondisi struktur bangunan': 'kondisi_struktur_bangunan',
                    'relokasi': 'relokasi'
                }
                
                if not all(h in header for h in expected_headers):
                    flash(f"Header CSV tidak sesuai. Harap gunakan: {', '.join(expected_headers)}", 'danger')
                    return redirect(request.url)

                imported_count = 0
                for row in csv_input:
                    if len(row) == len(header):
                        row_data = dict(zip(header, row))
                        mapped_data = {header_mapping[k]: v for k, v in row_data.items() if k in header_mapping}
                        try:
                            new_entry = Dataset(**mapped_data)
                            db.session.add(new_entry)
                            imported_count += 1
                        except Exception as e:
                            flash(f"Gagal mengimpor baris: {row}. Error: {e}", 'warning')
                            db.session.rollback() 
                            continue
                db.session.commit()
                flash(f'{imported_count} data berhasil diimpor dari CSV!', 'success')
                return redirect(url_for('dataset'))
            else:
                flash('Format file tidak didukung. Harap unggah file CSV.', 'danger')
        return render_template('import_csv.html')


    # --- Rute C4.5 Tree & Calculation ---
    @app.route('/tree')
    @login_required
    def tree():
        # Menggunakan fungsi baru yang mengembalikan model dan data partisi
        model, feature_names, accuracy, precision, recall, f1, conf_matrix, partition_data, error_msg = get_c45_model_and_partition_data() 
        tree_image_base64 = None
        
        if error_msg:
            flash(error_msg, 'danger')
        elif model:
            try:
                dot_data = export_graphviz(model, out_file=None,
                                           feature_names=feature_names,
                                           class_names=['Tidak', 'Ya'],
                                           filled=True, rounded=True,
                                           special_characters=True)
                graph = graphviz.Source(dot_data, format="png")
                png_bytes = graph.pipe()
                tree_image_base64 = base64.b64encode(png_bytes).decode('utf-8')
            except Exception as e:
                flash(f"Gagal menghasilkan visualisasi pohon. Pastikan Graphviz terinstal dan ada di PATH. Error: {e}", 'danger')
                tree_image_base64 = None

        print(f"DEBUG: partition_data diterima di rute tree: {partition_data}") # Debugging
        return render_template('tree.html', 
                               tree_image_base64=tree_image_base64, 
                               accuracy=accuracy,
                               precision=precision,
                               recall=recall,
                               f1=f1,
                               conf_matrix=conf_matrix,
                               partition_data=partition_data, # Meneruskan data partisi
                               error_msg=error_msg)

    @app.route('/calculation', methods=['GET', 'POST'])
    @login_required
    def calculation():
        model, feature_names, accuracy, precision, recall, f1, conf_matrix, partition_data, error_msg = get_c45_model_and_partition_data() 
        
        
        model_info = "Model C4.5 berhasil dilatih."
        feature_importances = None
        if model and feature_names:
            importances = model.feature_importances_
            feature_importances = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
                        
        return render_template('calculation.html', model_info=model_info, feature_importances=feature_importances, accuracy=accuracy, precision=precision, recall=recall, f1=f1, conf_matrix=conf_matrix)

    @app.route('/predict', methods=['GET', 'POST'])
    # Hapus dekorator @login_required di bawah ini untuk mengizinkan akses tanpa login
    # @login_required 
    def predict(): 
        model, feature_names, _, _, _, _, _, partition_data, error_msg = get_c45_model_and_partition_data() 
        prediction_result = None
        
        jenis_bencana_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'JENIS_BENCANA').all()]
        kecamatan_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'KECAMATAN').all()]
        desa_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'DESA').all()]
        dukuh_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'DUKUH').all()] 
        nama_kk_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'NAMA_KEPALA_KELUARGA').all()] 
        status_kepemilikan_rumah_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'STATUS_KEPEMILIKAN_RUMAH').all()]
        kondisi_atap_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'KONDISI_ATAP').all()]
        kondisi_kolom_balok_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'KONDISI_KOLOM_BALOK').all()]
        kondisi_plesteran_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'KONDISI_PLESTERAN').all()]
        kondisi_lantai_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'KONDISI_LANTAI').all()]
        kondisi_pintu_jendela_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'KONDISI_PINTU_JENDELA').all()]
        kondisi_instalasi_listrik_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'KONDISI_INSTALASI_LISTRIK').all()]
        kondisi_struktur_bangunan_values = [na.nilai for na in NilaiAtribut.query.join(Atribut).filter(Atribut.nama == 'KONDISI_STRUKTUR_BANGUNAN').all()]

        if error_msg:
            flash(error_msg, 'danger')
        elif model:
            if request.method == 'POST':
                input_data = {
                    'jenis_bencana': request.form['jenis_bencana'],
                    'kecamatan': request.form['kecamatan'],
                    'desa': request.form['desa'],
                    'dukuh': request.form['dukuh'], 
                    'status_kepemilikan_rumah': request.form['status_kepemilikan_rumah'],
                    'kondisi_atap': request.form['kondisi_atap'],
                    'kondisi_kolom_balok': request.form['kondisi_kolom_balok'],
                    'kondisi_plesteran': request.form['kondisi_plesteran'],
                    'kondisi_lantai': request.form['kondisi_lantai'],
                    'kondisi_pintu_jendela': request.form['kondisi_pintu_jendela'],
                    'kondisi_instalasi_listrik': request.form['kondisi_instalasi_listrik'],
                    'kondisi_struktur_bangunan': request.form['kondisi_struktur_bangunan']
                }

                input_df_single = pd.DataFrame([input_data])

                input_encoded = pd.get_dummies(input_df_single).reindex(columns=feature_names, fill_value=0)
                
                # --- PENTING: Konversi semua kolom input_encoded ke tipe numerik (integer) secara eksplisit ---
                for col in input_encoded.columns:
                    if input_encoded[col].dtype == 'bool':
                        input_encoded[col] = input_encoded[col].astype(int)
                # ------------------------------------------------------------------------------------------------

                if not input_encoded.empty:
                    try:
                        prediction_numeric = model.predict(input_encoded)
                        predicted_label = 'Ya' if prediction_numeric[0] == 1 else 'Tidak'
                        prediction_result = predicted_label
                        flash(f'Prediksi Relokasi: {prediction_result}', 'info')
                    except Exception as e:
                        flash(f"Gagal melakukan prediksi. Error: {e}", 'danger')
                else:
                    flash('Gagal mengolah input prediksi.', 'danger')
        else:
            flash("Model belum siap untuk prediksi. Silakan periksa dataset.", 'warning')

        return render_template('predict.html',
                               prediction_result=prediction_result,
                               jenis_bencana_values=jenis_bencana_values,
                               kecamatan_values=kecamatan_values,
                               desa_values=desa_values,
                               dukuh_values=dukuh_values, 
                               nama_kk_values=nama_kk_values,
                               status_kepemilikan_rumah_values=status_kepemilikan_rumah_values,
                               kondisi_atap_values=kondisi_atap_values,
                               kondisi_kolom_balok_values=kondisi_kolom_balok_values,
                               kondisi_plesteran_values=kondisi_plesteran_values,
                               kondisi_lantai_values=kondisi_lantai_values,
                               kondisi_pintu_jendela_values=kondisi_pintu_jendela_values,
                               kondisi_instalasi_listrik_values=kondisi_instalasi_listrik_values,
                               kondisi_struktur_bangunan_values=kondisi_struktur_bangunan_values)

    @app.route('/top_priorities')
    @login_required
    def top_priorities():
        all_datasets = Dataset.query.all()
        if not all_datasets:
            flash('Tidak ada data yang tersedia untuk menentukan prioritas.', 'warning')
            return render_template('top_priorities.html', top_priorities=None)

        data_df = pd.DataFrame([{c.name: getattr(d, c.name) for c in d.__table__.columns} for d in all_datasets])

        features = [
            'jenis_bencana', 'kecamatan', 'desa', 'dukuh',
            'status_kepemilikan_rumah', 'kondisi_atap', 'kondisi_kolom_balok',
            'kondisi_plesteran', 'kondisi_lantai', 'kondisi_pintu_jendela',
            'kondisi_instalasi_listrik', 'kondisi_struktur_bangunan'
        ]
        target = 'relokasi'

        data_df[target] = data_df[target].replace(r'^\s*$', pd.NA, regex=True)
        data_df[target].fillna(data_df[target].mode()[0], inplace=True)
        data_df[target] = data_df[target].astype(str).str.strip().str.capitalize()

        X = pd.get_dummies(data_df[features])
        
        # --- PENTING: Konversi semua kolom X ke tipe numerik (integer) secara eksplisit ---
        for col in X.columns:
            if X[col].dtype == 'bool':
                X[col] = X[col].astype(int)
        # ----------------------------------------------------------------------------------

        y = data_df[target]

        model, feature_names, _, _, _, _, _, partition_data, error_msg = get_c45_model_and_partition_data()

        if error_msg:
            flash(error_msg, 'danger')
            return render_template('top_priorities.html', top_priorities=None)

        X_predict = X.reindex(columns=feature_names, fill_value=0)

        predictions_numeric = model.predict(X_predict)
        
        data_df['prediksi_relokasi'] = ['Ya' if p == 1 else 'Tidak' for p in predictions_numeric]

        prioritized_houses_df = data_df[data_df['prediksi_relokasi'] == 'Ya'].copy()

        def get_damage_priority(kondisi):
            if kondisi == 'Rusak Berat':
                return 3
            elif kondisi == 'Rusak Sedang':
                return 2
            elif kondisi == 'Rusak Ringan':
                return 1
            return 0

        prioritized_houses_df['priority_score'] = prioritized_houses_df.apply(
            lambda row: sum([
                get_damage_priority(row['kondisi_struktur_bangunan']),
                get_damage_priority(row['kondisi_atap']),
                get_damage_priority(row['kondisi_kolom_balok']),
                get_damage_priority(row['kondisi_plesteran']),
                get_damage_priority(row['kondisi_lantai']),
                get_damage_priority(row['kondisi_pintu_jendela']),
                get_damage_priority(row['kondisi_instalasi_listrik'])
            ]), axis=1
        )
        
        prioritized_houses_df = prioritized_houses_df.sort_values(by='priority_score', ascending=False)

        top_10_priorities = prioritized_houses_df.head(10).to_dict(orient='records')

        return render_template('top_priorities.html', top_priorities=top_10_priorities)

    if __name__ == '__main__':
        app.run(debug=True)
