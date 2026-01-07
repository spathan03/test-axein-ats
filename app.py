# app.py - Flask backend optimized for Render.com
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import os
import json
import tempfile
import subprocess
import threading
import uuid
import time
from datetime import datetime
from pathlib import Path
import shutil

app = Flask(__name__)
CORS(app)  # Allow all origins for simplicity

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'pdf', 'docx', 'txt'}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB

# Create directories
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs('temp', exist_ok=True)

# Store analysis jobs (in production, use Redis)
analysis_jobs = {}
job_lock = threading.Lock()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def run_resume_analysis(resume_path, target_role="", use_ai=True):
    """Run the resume profiler script and return results"""
    try:
        # Prepare command
        cmd = ['python', 'resume_profiler_pro.py', resume_path]
        
        if target_role and target_role.strip():
            cmd.extend(['--target-role', target_role])
        
        if not use_ai:
            cmd.append('--no-ai')
        
        print(f"Running command: {' '.join(cmd)}")
        
        # Run the analysis
        start_time = time.time()
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,
            cwd=os.getcwd()
        )
        execution_time = time.time() - start_time
        
        print(f"Analysis completed in {execution_time:.1f}s")
        print(f"Exit code: {result.returncode}")
        
        if result.stderr:
            print(f"Stderr: {result.stderr[:500]}")
        
        # Look for generated JSON report
        json_report = find_json_report()
        
        return {
            'success': result.returncode == 0,
            'stdout': result.stdout[-1000:] if result.stdout else "",  # last 1000 chars
            'stderr': result.stderr,
            'json_report': json_report,
            'execution_time': execution_time
        }
        
    except subprocess.TimeoutExpired:
        return {
            'success': False,
            'stdout': '',
            'stderr': 'Analysis timed out after 5 minutes',
            'json_report': None,
            'execution_time': 300
        }
    except Exception as e:
        return {
            'success': False,
            'stdout': '',
            'stderr': str(e),
            'json_report': None,
            'execution_time': 0
        }

def find_json_report():
    """Find the most recent JSON report file"""
    try:
        # Look for JSON reports in current directory
        json_files = list(Path('.').glob('*_Resume_Profile_Report.json'))
        
        if json_files:
            # Get the most recent file
            latest_file = max(json_files, key=lambda x: x.stat().st_mtime)
            print(f"Found report: {latest_file}")
            
            with open(latest_file, 'r', encoding='utf-8') as f:
                report = json.load(f)
            
            # Clean up the file
            try:
                os.remove(latest_file)
            except:
                pass
            
            return report
        
        # Also check for Candidate report (fallback)
        candidate_file = Path('Candidate_Resume_Profile_Report.json')
        if candidate_file.exists():
            with open(candidate_file, 'r', encoding='utf-8') as f:
                report = json.load(f)
            try:
                os.remove(candidate_file)
            except:
                pass
            return report
    
    except Exception as e:
        print(f"Error finding JSON report: {e}")
    
    return None

@app.route('/')
def home():
    return jsonify({
        'status': 'running',
        'service': 'Resume Profiler Pro API',
        'version': '3.0.0',
        'endpoints': {
            '/api/analyze': 'POST - Analyze resume',
            '/api/status/<job_id>': 'GET - Check job status',
            '/api/health': 'GET - Health check'
        }
    })

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'service': 'resume-profiler-pro'
    })

@app.route('/api/analyze', methods=['POST'])
def analyze_resume():
    """Start resume analysis"""
    try:
        # Check if file is present
        if 'resume' not in request.files:
            return jsonify({'error': 'No resume file provided'}), 400
        
        file = request.files['resume']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'File type not allowed. Please upload PDF, DOCX, or TXT.'}), 400
        
        # Generate unique job ID
        job_id = str(uuid.uuid4())
        
        # Save uploaded file
        file_ext = Path(file.filename).suffix
        temp_filename = f"{job_id}{file_ext}"
        upload_path = os.path.join(UPLOAD_FOLDER, temp_filename)
        file.save(upload_path)
        
        # Get parameters
        target_role = request.form.get('target_role', '')
        use_ai = request.form.get('use_ai', 'true').lower() == 'true'
        
        # Initialize job
        with job_lock:
            analysis_jobs[job_id] = {
                'status': 'processing',
                'progress': 0,
                'result': None,
                'error': None,
                'created_at': datetime.now().isoformat(),
                'file_path': upload_path,
                'target_role': target_role,
                'use_ai': use_ai
            }
        
        # Start analysis in background thread
        def analyze_background():
            try:
                # Update progress to 30%
                with job_lock:
                    analysis_jobs[job_id]['progress'] = 30
                
                # Run analysis
                result = run_resume_analysis(upload_path, target_role, use_ai)
                
                with job_lock:
                    if result['success'] and result['json_report']:
                        analysis_jobs[job_id]['status'] = 'completed'
                        analysis_jobs[job_id]['progress'] = 100
                        analysis_jobs[job_id]['result'] = result['json_report']
                    else:
                        analysis_jobs[job_id]['status'] = 'failed'
                        analysis_jobs[job_id]['error'] = result['stderr'] or 'Analysis failed'
                    
                    # Clean up uploaded file
                    try:
                        if os.path.exists(upload_path):
                            os.remove(upload_path)
                    except Exception as e:
                        print(f"Error cleaning up file: {e}")
                
                # Also clean up any other generated files
                cleanup_generated_files()
                
            except Exception as e:
                with job_lock:
                    analysis_jobs[job_id]['status'] = 'failed'
                    analysis_jobs[job_id]['error'] = str(e)
                
                # Clean up on error
                try:
                    if os.path.exists(upload_path):
                        os.remove(upload_path)
                except:
                    pass
        
        # Start background thread
        thread = threading.Thread(target=analyze_background)
        thread.daemon = True
        thread.start()
        
        return jsonify({
            'success': True,
            'job_id': job_id,
            'message': 'Analysis started successfully',
            'status_url': f'/api/status/{job_id}'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/status/<job_id>', methods=['GET'])
def get_job_status(job_id):
    """Check status of analysis job"""
    with job_lock:
        if job_id not in analysis_jobs:
            return jsonify({'error': 'Job not found'}), 404
        
        job = analysis_jobs[job_id]
        
        response = {
            'job_id': job_id,
            'status': job['status'],
            'progress': job['progress'],
            'created_at': job['created_at']
        }
        
        if job['status'] == 'completed':
            response['result'] = job['result']
        elif job['status'] == 'failed':
            response['error'] = job['error']
        
        return jsonify(response)

def cleanup_generated_files():
    """Clean up any generated report files"""
    try:
        # Clean up all generated files
        patterns = [
            '*_Resume_Profile_Report.json',
            '*_Resume_Profile_Report.pdf',
            '*_Resume_Profile_Report.txt',
            'Candidate_Resume_Profile_Report.*'
        ]
        
        for pattern in patterns:
            for file in Path('.').glob(pattern):
                try:
                    os.remove(file)
                except:
                    pass
        
        # Also clean up temp directory
        temp_dir = Path('temp')
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
            os.makedirs(temp_dir, exist_ok=True)
            
    except Exception as e:
        print(f"Error cleaning up files: {e}")

# Clean up old jobs (older than 1 hour)
def cleanup_old_jobs():
    """Remove old jobs from memory"""
    current_time = datetime.now()
    to_remove = []
    
    with job_lock:
        for job_id, job in analysis_jobs.items():
            created_at = datetime.fromisoformat(job['created_at'])
            age_hours = (current_time - created_at).total_seconds() / 3600
            
            if age_hours > 1:  # Older than 1 hour
                to_remove.append(job_id)
        
        for job_id in to_remove:
            del analysis_jobs[job_id]

@app.before_request
def before_request():
    # Clean up old jobs occasionally
    if len(analysis_jobs) > 50:  # If we have many jobs
        cleanup_old_jobs()

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)