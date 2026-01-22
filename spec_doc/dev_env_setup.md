 supatoneTTS 개발 환경 세팅 계획                                                                    
                                                                                                    
 현재 상태                                                                                          
 ┌───────────────┬─────────────────┐                                                                
 │     항목      │      상태       │                                                                
 ├───────────────┼─────────────────┤                                                                
 │ Python        │ 3.12.3 설치됨   │                                                                
 ├───────────────┼─────────────────┤                                                                
 │ uv            │ 0.9.18 설치됨   │                                                                
 ├───────────────┼─────────────────┤                                                                
 │ ffmpeg        │ 미설치          │                                                                
 ├───────────────┼─────────────────┤                                                                
 │ Git LFS       │ 미설치          │                                                                
 ├───────────────┼─────────────────┤                                                                
 │ 프로젝트 구조 │ spec_doc만 존재 │                                                                
 └───────────────┴─────────────────┘                                                                
 ---                                                                                                
 세팅 단계                                                                                          
                                                                                                    
 1. 시스템 패키지 설치                                                                              
                                                                                                    
 sudo apt update                                                                                    
 sudo apt install -y ffmpeg git-lfs                                                                 
 git lfs install                                                                                    
                                                                                                    
 2. 디렉토리 구조 생성                                                                              
                                                                                                    
 cd /home/yoon/works/supatoneTTS                                                                    
                                                                                                    
 # 소스 디렉토리                                                                                    
 mkdir -p src/{model,tts,api,services,utils}                                                        
                                                                                                    
 # 리소스 디렉토리                                                                                  
 mkdir -p assets/{onnx,voice_styles}                                                                
 mkdir -p static tests output logs                                                                  
                                                                                                    
 # __init__.py 생성                                                                                 
 touch src/__init__.py src/model/__init__.py src/tts/__init__.py                                    
 touch src/api/__init__.py src/services/__init__.py src/utils/__init__.py                           
 touch tests/__init__.py                                                                            
                                                                                                    
 3. 가상환경 생성                                                                                   
                                                                                                    
 uv venv --python 3.12 .venv                                                                        
 source .venv/bin/activate                                                                          
                                                                                                    
 4. requirements.txt 생성 및 설치                                                                   
                                                                                                    
 파일: /home/yoon/works/supatoneTTS/requirements.txt                                                
 # Web Framework                                                                                    
 fastapi==0.115.0                                                                                   
 uvicorn[standard]==0.34.0                                                                          
 python-multipart==0.0.18                                                                           
                                                                                                    
 # ONNX Runtime                                                                                     
 onnxruntime==1.20.0                                                                                
                                                                                                    
 # Audio Processing                                                                                 
 soundfile==0.12.1                                                                                  
 numpy>=1.24.0,<2.0.0                                                                               
 pydub==0.25.1                                                                                      
 aiofiles==24.1.0                                                                                   
                                                                                                    
 # Configuration                                                                                    
 pydantic-settings==2.6.0                                                                           
                                                                                                    
 # Scheduling                                                                                       
 apscheduler==3.10.4                                                                                
                                                                                                    
 # Testing                                                                                          
 pytest==8.3.0                                                                                      
 pytest-asyncio==0.24.0                                                                             
 httpx==0.28.0                                                                                      
                                                                                                    
 uv pip install -r requirements.txt                                                                 
                                                                                                    
 5. 설정 파일 생성                                                                                  
                                                                                                    
 파일: .gitignore                                                                                   
 __pycache__/                                                                                       
 *.py[cod]                                                                                          
 .venv/                                                                                             
 .env                                                                                               
 logs/                                                                                              
 output/                                                                                            
 *.wav                                                                                              
 *.mp3                                                                                              
 assets/onnx/*.onnx                                                                                 
 assets/onnx/*.bin                                                                                  
 .pytest_cache/                                                                                     
 .mypy_cache/                                                                                       
 .DS_Store                                                                                          
                                                                                                    
 파일: .env.example                                                                                 
 TTS_SERVER_HOST=127.0.0.1                                                                          
 TTS_SERVER_PORT=8000                                                                               
 TTS_MODEL_PATH=assets/onnx                                                                         
 TTS_VOICE_STYLES_PATH=assets/voice_styles                                                          
 TTS_OUTPUT_DIR=output                                                                              
 TTS_MAX_TEXT_LENGTH=5000                                                                           
 TTS_LOG_LEVEL=INFO                                                                                 
                                                                                                    
 6. Git 저장소 초기화                                                                               
                                                                                                    
 git init                                                                                           
 git add .                                                                                          
 git commit -m "feat: initial project structure"                                                    
                                                                                                    
 # Git LFS 설정                                                                                     
 git lfs track "assets/onnx/*.onnx"                                                                 
 git lfs track "assets/onnx/*.bin"                                                                  
 git add .gitattributes                                                                             
 git commit -m "chore: configure Git LFS"                                                           
                                                                                                    
 7. 모델 다운로드                                                                                   
                                                                                                    
 git clone https://huggingface.co/Supertone/supertonic-2 assets/supertonic-2-temp                   
 mv assets/supertonic-2-temp/*.onnx assets/onnx/ 2>/dev/null || true                                
 mv assets/supertonic-2-temp/*.json assets/onnx/ 2>/dev/null || true                                
 rm -rf assets/supertonic-2-temp                                                                    
                                                                                                    
 ---                                                                                                
 생성할 파일 목록                                                                                   
 ┌──────────────────────────┬──────────────────────┐                                                
 │           파일           │         설명         │                                                
 ├──────────────────────────┼──────────────────────┤                                                
 │ requirements.txt         │ Python 의존성        │                                                
 ├──────────────────────────┼──────────────────────┤                                                
 │ .gitignore               │ Git 제외 규칙        │                                                
 ├──────────────────────────┼──────────────────────┤                                                
 │ .env.example             │ 환경변수 템플릿      │                                                
 ├──────────────────────────┼──────────────────────┤                                                
 │ src/__init__.py (외 6개) │ Python 패키지 초기화 │                                                
 ├──────────────────────────┼──────────────────────┤                                                
 │ tests/__init__.py        │ 테스트 패키지        │                                                
 └──────────────────────────┴──────────────────────┘                                                
 ---                                                                                                
 검증 방법                                                                                          
                                                                                                    
 # 1. 가상환경 확인                                                                                 
 source .venv/bin/activate                                                                          
 which python  # .venv/bin/python 확인                                                              
                                                                                                    
 # 2. 의존성 확인                                                                                   
 python -c "import fastapi, onnxruntime, soundfile; print('OK')"                                    
                                                                                                    
 # 3. ffmpeg 확인                                                                                   
 ffmpeg -version                                                                                    
                                                                                                    
 # 4. 디렉토리 확인                                                                                 
 ls -la src/ assets/ tests/                                                                         
                                                                                                    
 ---                                                                                                
 예상 소요 시간                                                                                     
                                                                                                    
 - 시스템 패키지: 1분                                                                               
 - 디렉토리 생성: 30초                                                                              
 - 가상환경 + 의존성: 2분                                                                           
 - 설정 파일: 1분                                                                                   
 - Git 초기화: 30초                                                                                 
 - 모델 다운로드: 5-10분 (네트워크 속도에 따라)                                                     
                                                                                                    
 총 예상: 10-15분                        