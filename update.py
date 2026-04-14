#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
道路风险预测模型 - Google Colab优化版本
专门适配Google Colab环境，包含自动检测和适配功能

作者：AI助手
日期：2024
"""
# 基础工具
import os
import sys
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import platform
import subprocess
from datetime import datetime, timedelta

# sklearn 工具
from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score
)
# 只保留XGBoost相关导入
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif, SelectFromModel
from sklearn.ensemble import RandomForestClassifier

# 不平衡学习
from imblearn.combine import SMOTEENN
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import EditedNearestNeighbours

# 梯度提升
from xgboost import XGBClassifier

# 可解释性分析
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("警告: SHAP 未安装，将跳过SHAP分析")

try:
    from alibi.explainers import ALE
    ALE_AVAILABLE = True
except (ImportError, ValueError, AttributeError) as e:
    ALE_AVAILABLE = False
    print(f"警告: Alibi 导入失败 ({type(e).__name__}: {e})，将跳过ALE分析")
    print("建议安装命令: pip install --upgrade numpy alibi")

# 超参数优化
try:
    import optuna
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    print("警告: Optuna 未安装，将跳过超参数优化")

# CatBoost
try:
    from catboost import CatBoostClassifier
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    print("警告: CatBoost 未安装，将跳过CatBoost模型")


warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class ColabRoadRiskPredictor:
    def __init__(self, data_path=None, fast_mode=False, test_mode=False):
        """初始化Colab道路风险预测器"""
        self.data_path = data_path
        self.df = None
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = RobustScaler()
        self.feature_names = None
        self.models = {}
        self.results = {}
        self.target_encoders = {}
        self.is_colab = self._detect_colab()
        self.has_gpu = self._detect_gpu()
        self.fast_mode = fast_mode  # 快速模式标志
        self.test_mode = test_mode  # 测试模式标志
        self.gpu_memory_limit = None  # GPU内存限制
        self.use_cupy = False  # 是否使用CuPy
        
        if self.fast_mode:
            print("🚀 快速模式已启用 - 将大幅减少训练时间")
        
        if self.test_mode:
            print("🧪 测试模式已启用 - 使用最小数据集进行快速测试")
        
        # 初始化GPU设置
        if self.has_gpu:
            self._setup_gpu_environment()
        
        # 初始化进度跟踪
        self.progress_info = {
            'total_steps': 0,
            'current_step': 0,
            'start_time': None,
            'step_times': [],
            'overall_start_time': None,
            'phase_times': {}
        }

    def _detect_colab(self):
        """检测是否在Google Colab环境"""
        try:
            import google.colab
            return True
        except ImportError:
            return False

    def _detect_gpu(self):
        """检测是否有GPU可用"""
        gpu_available = False
        gpu_frameworks = []
        
        print("🔍 开始GPU检测...")
        
        # 检测PyTorch GPU
        try:
            import torch
            if torch.cuda.is_available():
                gpu_available = True
                gpu_frameworks.append('pytorch')
                print(f"✓ PyTorch GPU可用: {torch.cuda.get_device_name(0)}")
            else:
                print("⚠️ PyTorch已安装但GPU不可用")
        except ImportError:
            print("⚠️ PyTorch未安装")
        
        # 检测TensorFlow GPU
        try:
            import tensorflow as tf
            gpus = tf.config.list_physical_devices('GPU')
            if len(gpus) > 0:
                gpu_available = True
                gpu_frameworks.append('tensorflow')
                print(f"✓ TensorFlow GPU可用: {len(gpus)}个GPU")
            else:
                print("⚠️ TensorFlow已安装但GPU不可用")
        except ImportError:
            print("⚠️ TensorFlow未安装")
        
        # 检测CuPy (CUDA加速的NumPy)
        try:
            import cupy as cp
            if cp.cuda.runtime.getDeviceCount() > 0:
                gpu_available = True
                gpu_frameworks.append('cupy')
                print(f"✓ CuPy GPU可用: {cp.cuda.runtime.getDeviceCount()}个GPU")
            else:
                print("⚠️ CuPy已安装但GPU不可用")
        except ImportError:
            print("⚠️ CuPy未安装")
        except Exception as e:
            print(f"⚠️ CuPy导入失败: {e}")
        
        # 检测CUDA运行时
        try:
            result = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
            if result.returncode == 0:
                gpu_available = True
                gpu_frameworks.append('cuda')
                print("✓ CUDA运行时可用")
                # 显示GPU信息
                lines = result.stdout.split('\n')
                for line in lines:
                    if 'NVIDIA' in line and 'Driver Version' in line:
                        print(f"  {line.strip()}")
            else:
                print("⚠️ nvidia-smi命令失败")
        except FileNotFoundError:
            print("⚠️ nvidia-smi未找到，可能未安装NVIDIA驱动")
        except Exception as e:
            print(f"⚠️ CUDA检测失败: {e}")
        
        if gpu_available:
            print(f"🚀 检测到GPU支持: {', '.join(gpu_frameworks)}")
        else:
            print("⚠️ 未检测到GPU支持，将使用CPU")
            print("💡 如需使用GPU，请确保：")
            print("  1. 安装了NVIDIA GPU驱动")
            print("  2. 安装了CUDA工具包")
            print("  3. 安装了CuPy: pip install cupy-cuda12x")
            print("  4. 安装了支持GPU的XGBoost: pip install xgboost[gpu]")
            
        return gpu_available

    def _setup_gpu_environment(self):
        """设置GPU环境"""
        print("🔧 设置GPU环境...")
        
        # 设置GPU内存增长
        try:
            import tensorflow as tf
            gpus = tf.config.experimental.list_physical_devices('GPU')
            if gpus:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                print("✓ TensorFlow GPU内存增长已启用")
        except:
            pass
        
        # 设置PyTorch GPU
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                print(f"✓ PyTorch GPU缓存已清空")
        except:
            pass
        
        # 检测CuPy
        try:
            import cupy as cp
            self.use_cupy = True
            print(f"✓ CuPy已启用，GPU内存: {cp.cuda.Device().mem_info[1] / 1024**3:.1f}GB")
        except ImportError:
            print("⚠️ CuPy未安装，将使用CPU进行数值计算")
            self.use_cupy = False

    def _to_gpu(self, data):
        """将数据转移到GPU"""
        if not self.use_cupy:
            return data
        
        try:
            import cupy as cp
            if isinstance(data, np.ndarray):
                return cp.asarray(data)
            elif hasattr(data, 'values'):  # pandas DataFrame
                return cp.asarray(data.values)
            return data
        except:
            return data

    def _to_cpu(self, data):
        """将数据从GPU转移到CPU"""
        if not self.use_cupy:
            return data
        
        try:
            import cupy as cp
            if isinstance(data, cp.ndarray):
                return cp.asnumpy(data)
            return data
        except:
            return data

    def _clear_gpu_memory(self):
        """清理GPU内存"""
        if not self.use_cupy:
            return
        
        try:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
            print("✓ GPU内存已清理")
        except:
            pass
    
    def _optimize_memory_usage(self):
        """优化内存使用"""
        try:
            # 清理Python垃圾回收
            import gc
            gc.collect()
            
            # 如果使用GPU，清理GPU内存
            if self.has_gpu:
                self._clear_gpu_memory()
            
            print("✓ 内存优化完成")
        except Exception as e:
            print(f"内存优化失败: {e}")
    
    def _check_gpu_requirements(self):
        """检查GPU要求并提供安装建议"""
        print("\n🔍 检查GPU要求...")
        
        # 检查XGBoost GPU支持
        try:
            import xgboost as xgb
            if hasattr(xgb, 'XGBClassifier'):
                print("✓ XGBoost已安装")
            else:
                print("⚠️ XGBoost版本可能不支持GPU")
        except ImportError:
            print("❌ XGBoost未安装")
            return False
        
        # 使用已有的GPU检测逻辑
        return self._detect_gpu()

    def system_detection(self):
        """综合系统环境检测"""
        print("=" * 80)
        print("🔍 系统环境综合检测")
        print("=" * 80)
        
        # 1. 基础环境检测
        print("\n📋 1. 基础环境检测")
        print("-" * 40)
        
        # Python版本
        print(f"Python版本: {sys.version}")
        
        # 操作系统
        print(f"操作系统: {platform.system()} {platform.release()}")
        print(f"架构: {platform.machine()}")
        
        # 2. 硬件检测
        print("\n💻 2. 硬件检测")
        print("-" * 40)
        
        # CPU和内存信息
        try:
            import psutil
            cpu_count = psutil.cpu_count()
            cpu_freq = psutil.cpu_freq()
            print(f"CPU核心数: {cpu_count}")
            if cpu_freq:
                print(f"CPU频率: {cpu_freq.max:.2f} MHz")
            
            memory = psutil.virtual_memory()
            print(f"总内存: {memory.total / 1024**3:.2f} GB")
            print(f"可用内存: {memory.available / 1024**3:.2f} GB")
            print(f"内存使用率: {memory.percent:.1f}%")
        except ImportError:
            print("⚠️ psutil未安装，无法获取硬件信息")
        
        # 3. GPU检测
        print("\n🎮 3. GPU检测")
        print("-" * 40)
        
        gpu_available = self._detect_gpu()
        
        # 4. 机器学习库检测
        print("\n🤖 4. 机器学习库检测")
        print("-" * 40)
        
        # 检查主要ML库
        ml_libraries = [
            ('numpy', 'NumPy'),
            ('pandas', 'Pandas'),
            ('sklearn', 'Scikit-learn'),
            ('xgboost', 'XGBoost'),
            ('matplotlib', 'Matplotlib'),
            ('seaborn', 'Seaborn'),
            ('imblearn', 'Imbalanced-learn'),
            ('shap', 'SHAP'),
            ('optuna', 'Optuna'),
            ('catboost', 'CatBoost')
        ]
        
        for lib, name in ml_libraries:
            try:
                __import__(lib)
                print(f"✓ {name} 已安装")
            except ImportError:
                print(f"❌ {name} 未安装")
        
        # 5. 性能测试
        print("\n⚡ 5. 性能测试")
        print("-" * 40)
        
        # CPU性能测试
        
        print("测试CPU计算性能...")
        start_time = time.time()
        # 简单的矩阵运算测试
        a = np.random.rand(1000, 1000)
        b = np.random.rand(1000, 1000)
        c = np.dot(a, b)
        cpu_time = time.time() - start_time
        print(f"CPU矩阵运算时间: {cpu_time:.3f}秒")
        
        # GPU性能测试（如果可用）
        if gpu_available:
            print("测试GPU计算性能...")
            try:
                import cupy as cp
                start_time = time.time()
                a_gpu = cp.asarray(a)
                b_gpu = cp.asarray(b)
                c_gpu = cp.dot(a_gpu, b_gpu)
                cp.cuda.Stream.null.synchronize()
                gpu_time = time.time() - start_time
                speedup = cpu_time / gpu_time
                print(f"GPU矩阵运算时间: {gpu_time:.3f}秒")
                print(f"GPU加速比: {speedup:.2f}x")
            except Exception as e:
                print(f"GPU性能测试失败: {e}")
        
        # 6. 环境建议
        print("\n💡 6. 环境建议")
        print("-" * 40)
        
        if gpu_available:
            print("✅ 系统支持GPU加速，建议使用GPU模式训练")
        else:
            print("⚠️ 系统不支持GPU，将使用CPU模式")
            print("如需GPU支持，请安装：")
            print("  - NVIDIA GPU驱动")
            print("  - CUDA工具包")
            print("  - CuPy: pip install cupy-cuda12x")
            print("  - GPU版XGBoost: pip install xgboost[gpu]")
        
        # 检查内存是否足够
        try:
            import psutil
            memory = psutil.virtual_memory()
            if memory.available < 2 * 1024**3:  # 小于2GB
                print("⚠️ 可用内存不足2GB，建议关闭其他程序")
            else:
                print("✅ 内存充足，可以正常训练")
        except ImportError:
            print("⚠️ 无法检查内存状态")
        
        print("\n" + "=" * 80)
        print("🔍 系统检测完成")
        print("=" * 80)
        
        return gpu_available

    def _get_gpu_memory_info(self):
        """获取GPU内存信息"""
        if not self.use_cupy:
            return "GPU不可用"
        
        try:
            import cupy as cp
            mempool = cp.get_default_memory_pool()
            used = mempool.used_bytes() / 1024**3
            total = cp.cuda.Device().mem_info[1] / 1024**3
            return f"GPU内存: {used:.1f}GB / {total:.1f}GB"
        except:
            return "GPU内存信息不可用"

    def _init_progress(self, total_steps, step_name="处理"):
        """初始化进度跟踪"""
        self.progress_info['total_steps'] = total_steps
        self.progress_info['current_step'] = 0
        self.progress_info['start_time'] = time.time()
        self.progress_info['step_times'] = []
        self.progress_info['step_name'] = step_name
        print(f"\n🚀 开始{step_name}，共 {total_steps:,} 个步骤")

    def _update_progress(self, current_step, batch_size=100, extra_info=""):
        """更新进度显示"""
        self.progress_info['current_step'] = current_step
        
        # 计算进度百分比
        progress_pct = (current_step / self.progress_info['total_steps']) * 100
        
        # 计算已用时间
        elapsed_time = time.time() - self.progress_info['start_time']
        
        # 计算预计剩余时间
        if current_step > 0:
            avg_time_per_step = elapsed_time / current_step
            remaining_steps = self.progress_info['total_steps'] - current_step
            estimated_remaining = avg_time_per_step * remaining_steps
            eta = datetime.now() + timedelta(seconds=estimated_remaining)
            eta_str = eta.strftime("%H:%M:%S")
        else:
            eta_str = "计算中..."
        
        # 每100条记录显示一次进度
        if current_step % batch_size == 0 or current_step == self.progress_info['total_steps']:
            # 创建进度条
            bar_length = 30
            filled_length = int(bar_length * current_step // self.progress_info['total_steps'])
            bar = '█' * filled_length + '░' * (bar_length - filled_length)
            
            # 显示进度信息
            print(f"\r{self.progress_info['step_name']}进度: |{bar}| {progress_pct:5.1f}% "
                  f"({current_step:,}/{self.progress_info['total_steps']:,}) "
                  f"⏱️ {elapsed_time:.1f}s 预计完成: {eta_str} {extra_info}", end='', flush=True)
            
            # 如果是最后一步，换行
            if current_step == self.progress_info['total_steps']:
                print()  # 换行

    def _finish_progress(self, success=True):
        """完成进度显示"""
        total_time = time.time() - self.progress_info['start_time']
        if success:
            print(f"✅ {self.progress_info['step_name']}完成！总用时: {total_time:.1f}秒")
        else:
            print(f"❌ {self.progress_info['step_name']}失败！用时: {total_time:.1f}秒")
        
        # 记录阶段时间
        if 'step_name' in self.progress_info:
            self.progress_info['phase_times'][self.progress_info['step_name']] = total_time

    def _init_overall_progress(self):
        """初始化总体进度跟踪"""
        self.progress_info['overall_start_time'] = time.time()
        print("\n🚀 开始整体训练流程...")
        print("=" * 60)

    def _show_overall_progress(self, phase_name):
        """显示总体进度"""
        if self.progress_info['overall_start_time']:
            total_elapsed = time.time() - self.progress_info['overall_start_time']
            print(f"\n📊 总体进度 - {phase_name}")
            print(f"⏱️ 已用时间: {total_elapsed:.1f}秒")
            
            # 显示各阶段用时
            if self.progress_info['phase_times']:
                print("📈 各阶段用时:")
                for phase, phase_time in self.progress_info['phase_times'].items():
                    print(f"  - {phase}: {phase_time:.1f}秒")

    def install_dependencies(self, skip_install=False):
        """安装必要的依赖包"""
        if skip_install:
            print("跳过依赖安装（用户指定）")
            return
            
        print("正在检查和安装依赖包...")
        import subprocess
        import sys
        
        # 检查是否在本地环境
        is_local = not self.is_colab
        if is_local:
            print("检测到本地环境，将进行智能依赖检查")
        
        # 首先更新numpy以避免兼容性问题（仅在需要时）
        try:
            import numpy as np
            print("✓ numpy 已安装")
        except ImportError:
            print("更新numpy以避免兼容性问题...")
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--upgrade', 'numpy', '--quiet'])
            print("✓ numpy 安装完成")
        
        packages = [
            'imbalanced-learn',
            'xgboost', 
            'lightgbm',
            'catboost',
            'shap',
            'optuna'
        ]
        
        # GPU加速包
        gpu_packages = [
            'cupy-cuda12x',  # CuPy for CUDA 12.x
            'cupy-cuda11x',  # CuPy for CUDA 11.x (备用)
            'cupy',          # 通用CuPy
            'numba',         # JIT编译加速
            'cudf',          # GPU加速的pandas
            'cuml'           # GPU加速的sklearn
        ]
        
        # alibi 单独处理，因为可能有兼容性问题
        alibi_packages = [
            'alibi',
            'alibi[all]',
            'alibi==0.7.2'  # 指定稳定版本
        ]
        
        # 智能安装包
        for package in packages:
            try:
                # 检查包是否已安装
                if package == 'imbalanced-learn':
                    __import__('imblearn')
                elif package == 'xgboost':
                    __import__('xgboost')
                elif package == 'lightgbm':
                    __import__('lightgbm')
                elif package == 'catboost':
                    __import__('catboost')
                elif package == 'shap':
                    __import__('shap')
                elif package == 'alibi':
                    __import__('alibi')
                elif package == 'optuna':
                    __import__('optuna')
                
                if is_local:
                    print(f"✓ {package} 已安装")
                else:
                    print(f"✓ {package} 已安装")
                    
            except ImportError:
                if is_local:
                    print(f"⚠️ {package} 未安装，请手动安装: pip install {package}")
                else:
                    print(f"正在安装 {package}...")
                    try:
                        subprocess.check_call([sys.executable, '-m', 'pip', 'install', package, '--quiet'])
                        print(f"✓ {package} 安装完成")
                    except Exception as e:
                        print(f"⚠️ {package} 安装失败: {e}")
        
        # 单独处理 alibi 安装
        if is_local:
            print("本地环境：跳过alibi自动安装")
            try:
                __import__('alibi')
                print("✓ alibi 已安装")
            except ImportError:
                print("⚠️ alibi 未安装，请手动安装: pip install alibi")
        else:
            print("尝试安装 alibi...")
            alibi_installed = False
            for alibi_pkg in alibi_packages:
                try:
                    subprocess.check_call([sys.executable, '-m', 'pip', 'install', alibi_pkg, '--quiet'])
                    print(f"✓ {alibi_pkg} 安装完成")
                    alibi_installed = True
                    break
                except Exception as e:
                    print(f"⚠️ {alibi_pkg} 安装失败: {e}")
                    continue
            
            if not alibi_installed:
                print("✗ alibi 安装失败，将跳过ALE分析")
        
        # 安装GPU加速包
        if self.has_gpu:
            if is_local:
                print("本地环境：跳过GPU包自动安装")
                print("如需GPU加速，请手动安装: pip install cupy-cuda12x numba")
            else:
                print("检测到GPU，安装GPU加速包...")
                for gpu_pkg in gpu_packages:
                    try:
                        if gpu_pkg == 'cupy-cuda12x':
                            subprocess.check_call([sys.executable, '-m', 'pip', 'install', gpu_pkg, '--quiet'])
                            print(f"✓ {gpu_pkg} 安装完成")
                            break  # 只安装一个CuPy版本
                        elif gpu_pkg == 'cupy-cuda11x':
                            try:
                                subprocess.check_call([sys.executable, '-m', 'pip', 'install', gpu_pkg, '--quiet'])
                                print(f"✓ {gpu_pkg} 安装完成")
                                break
                            except:
                                continue
                        elif gpu_pkg == 'cupy':
                            try:
                                subprocess.check_call([sys.executable, '-m', 'pip', 'install', gpu_pkg, '--quiet'])
                                print(f"✓ {gpu_pkg} 安装完成")
                                break
                            except:
                                continue
                        else:
                            try:
                                subprocess.check_call([sys.executable, '-m', 'pip', 'install', gpu_pkg, '--quiet'])
                                print(f"✓ {gpu_pkg} 安装完成")
                            except Exception as e:
                                print(f"⚠️ {gpu_pkg} 安装失败: {e}")
                    except Exception as e:
                        print(f"⚠️ {gpu_pkg} 安装失败: {e}")
                        continue

    def setup_data_path(self):
        """设置数据路径"""
        if self.is_colab:
            print("Google Colab环境检测到，使用手动上传数据")
            from google.colab import files
            print("请上传 resolution.csv 文件...")
            uploaded = files.upload()
            for filename in uploaded.keys():
                if filename.endswith('.csv'):
                    self.data_path = filename
                    print(f"文件已上传: {filename}")
                    break
        else:
            # 本地环境：智能查找数据文件
            if not self.data_path:
                self.data_path = self._find_data_file()
            print(f"使用数据路径: {self.data_path}")
    
    def _find_data_file(self):
        """智能查找数据文件"""
        import os
        import glob
        
        # 可能的文件名
        possible_files = [
            'resolution.csv',
            'data.csv',
            'road_data.csv',
            'accident_data.csv',
            'traffic_data.csv'
        ]
        
        # 可能的目录
        possible_dirs = [
            '.',  # 当前目录
            'data',  # data目录
            'datasets',  # datasets目录
            'input',  # input目录
            'files'  # files目录
        ]
        
        print("🔍 正在查找数据文件...")
        
        # 1. 检查当前目录
        for filename in possible_files:
            if os.path.exists(filename):
                print(f"✓ 找到数据文件: {filename}")
                return filename
        
        # 2. 检查子目录
        for directory in possible_dirs:
            if os.path.exists(directory):
                for filename in possible_files:
                    filepath = os.path.join(directory, filename)
                    if os.path.exists(filepath):
                        print(f"✓ 找到数据文件: {filepath}")
                        return filepath
        
        # 3. 搜索所有CSV文件
        csv_files = []
        for directory in possible_dirs:
            if os.path.exists(directory):
                pattern = os.path.join(directory, "*.csv")
                csv_files.extend(glob.glob(pattern))
        
        if csv_files:
            print(f"找到以下CSV文件:")
            for i, file in enumerate(csv_files, 1):
                print(f"  {i}. {file}")
            
            # 如果有多个文件，选择第一个
            if len(csv_files) == 1:
                print(f"✓ 自动选择: {csv_files[0]}")
                return csv_files[0]
            else:
                print(f"⚠️ 找到多个CSV文件，使用第一个: {csv_files[0]}")
                return csv_files[0]
        
        # 4. 如果都没找到，返回默认值
        print("⚠️ 未找到数据文件，将使用默认路径: resolution.csv")
        print("请确保将数据文件放在以下位置之一:")
        print("  - 当前目录: resolution.csv")
        print("  - data/目录: data/resolution.csv")
        print("  - datasets/目录: datasets/resolution.csv")
        return 'resolution.csv'


    def load_and_preprocess_data(self):
        """加载和预处理数据"""
        print("=" * 60)
        print("步骤1: 数据加载和预处理")
        print("=" * 60)

        # 设置数据路径
        self.setup_data_path()

        # 检查文件是否存在
        if not os.path.exists(self.data_path):
            print(f"❌ 数据文件不存在: {self.data_path}")
            print("\n📁 请将数据文件放在以下位置之一:")
            print("  1. 当前目录: resolution.csv")
            print("  2. data/目录: data/resolution.csv")
            print("  3. datasets/目录: datasets/resolution.csv")
            print("  4. 使用命令行参数: python update.py --data-path /path/to/your/file.csv")
            raise FileNotFoundError(f"数据文件不存在: {self.data_path}")
        
        # 验证文件格式
        if not self.data_path.lower().endswith('.csv'):
            print(f"⚠️ 警告: 文件不是CSV格式: {self.data_path}")
        
        # 检查文件大小
        file_size = os.path.getsize(self.data_path)
        if file_size < 1024:  # 小于1KB
            print(f"⚠️ 警告: 文件可能为空或太小: {self.data_path} ({file_size} bytes)")
        else:
            print(f"✓ 文件大小: {file_size / 1024 / 1024:.2f} MB")

        # 加载数据
        print(f"正在加载数据: {self.data_path}")
        self.df = pd.read_csv(self.data_path, low_memory=False)
        print(f"原始数据形状: {self.df.shape}")
        
        # 添加数据加载进度显示
        total_rows = len(self.df)
        print(f"📊 数据加载完成，共 {total_rows:,} 条记录")
        print(f"📈 预计处理时间: {total_rows // 1000 + 1} 分钟")

        # 智能检测列名（支持新旧格式）
        def find_column(possible_names):
            """查找列名，支持多种可能的格式"""
            for name in possible_names:
                if name in self.df.columns:
                    return name
            return None
        
        # 定义列名映射
        column_mapping = {
            'target': find_column(['.INJ_SEV', 'INJ_SEV']),
            'month': find_column(['MONTH']),
            'day_week': find_column(['.DAY_WEEK', 'DAY_WEEK']),
            'hour': find_column(['.HOUR', 'HOUR']),
            'weather': find_column(['.WEATHER', 'WEATHER']),
            'lgt_cond': find_column(['.LGT_COND', 'LGT_COND']),
            'vspd_lim': find_column(['.VSPD_LIM', 'VSPD_LIM']),
            'vnum_lan': find_column(['.VNUM_LAN', 'VNUM_LAN']),
            'mod_year': find_column(['.YEAR', 'YEAR', 'MOD_YEAR', 'mod_year']),
            'body_typ': find_column(['.BODY_TYP', 'BODY_TYP']),
            'valign': find_column(['VALIGN']),
            'vprofile': find_column(['VPROFILE']),
            'vtrafcon': find_column(['.VTRAFCON', 'VTRAFCON']),
            'int_hwy': find_column(['.INT_HWY', 'INT_HWY']),
            'rollover': find_column(['.ROLLOVER', 'ROLLOVER']),
            'speedrel': find_column(['.SPEEDREL', 'SPEEDREL']),
            'alcohol': find_column(['.ALCOHOL', 'ALCOHOL']),
            'urbanicity': find_column(['.URBANICITY', 'URBANICITY']),
            'wrk_zone': find_column(['.WRK_ZONE', 'WRK_ZONE']),
            # 'year': find_column(['.YEAR', 'YEAR']),  # 冗余，已由mod_year覆盖
            # 新增缺失特征
            'age': find_column(['.AGE', 'AGE', 'age', 'Age', 'AGE_IM', 'AGE_IMPUTED']),
            'gender': find_column(['.SEX', 'SEX', 'GENDER', 'gender', 'Gender', 'sex', 'Sex']),
            'crash_type': find_column(['Sheet1.MAN_COLL', 'MAN_COLL', 'CRASH_TYPE', 'crash_type', 'Crash_Type', 'CRASH', 'crash', 'Crash']),
            'restraint': find_column(['REST_MIS', 'RESTRAINT', 'restraint', 'Restraint', 'REST_USE', 'rest_use', 'Rest_Use']),
            'casenum': find_column(['CASENUM', 'casenum', 'CaseNum', 'CASE_NUM', 'case_num'])
        }
        
        # 检查关键列是否存在
        missing_columns = [key for key, value in column_mapping.items() if value is None]
        if missing_columns:
            print(f"警告: 缺少以下关键列: {missing_columns}")
            print("将使用现有列进行训练")
        
        # 保存列名映射供后续使用
        self.column_mapping = column_mapping

        # 保留事故编号用于追踪，但不用于训练
        self.case_numbers = None
        casenum_col = self.column_mapping.get('casenum')
        if casenum_col and casenum_col in self.df.columns:
            self.case_numbers = self.df[casenum_col].copy()
            print(f"保留事故编号用于追踪: {casenum_col}")
        else:
            print("未找到事故编号列，将跳过追踪功能")

        # 处理缺失值
        print("处理缺失值...")
        cols_with_nan = [col for col in self.df.columns if self.df[col].isnull().sum() > 0]
        if cols_with_nan:
            self._init_progress(len(cols_with_nan), "缺失值处理")
            
            for i, col in enumerate(cols_with_nan):
                if self.df[col].isnull().sum() > 0:
                    if self.df[col].dtype == 'object' or self.df[col].nunique() < 20:
                        mode_value = self.df[col].mode()[0]
                        self.df[col] = self.df[col].fillna(mode_value)
                    else:
                        median_value = self.df[col].median()
                        self.df[col] = self.df[col].fillna(median_value)
                
                # 更新进度
                self._update_progress(i + 1, extra_info=f"列: {col}")
            
            self._finish_progress(success=True)
        else:
            print("✓ 没有发现缺失值")

        # 只保留有效目标变量
        original_size = len(self.df)
        target_col = self.column_mapping['target']
        if target_col:
            self.df = self.df[self.df[target_col].isin([1, 2, 3])]
            removed_count = original_size - len(self.df)
        else:
            print("错误: 未找到目标变量列")
            raise ValueError("未找到目标变量列")

        print(f"\n数据清理:")
        print(f"  原始样本: {original_size}")
        print(f"  移除异常值: {removed_count}")
        print(f"  保留样本: {len(self.df)}")
        print(f"  数据利用率: {len(self.df)/original_size*100:.1f}%")

        # 动态采样策略
        print(f"\n动态采样策略:")
        target_dist = self.df[target_col].value_counts().sort_index()
        print("原始分布:")
        for idx, count in target_dist.items():
            risk_name_map = {
                1: "无受伤",
                2: "轻伤",
                3: "重伤/死亡"
            }
            risk_name = risk_name_map.get(int(idx), "未知")
            print(f"  {idx}: {count} ({count/len(self.df)*100:.2f}%) - {risk_name}")

        # 智能采样策略 - 保持数据质量的同时提升速度
        total_samples = len(self.df)
        
        if self.test_mode:
            # 测试模式：智能采样保持代表性
            sample_sizes = {
                1: min(300, target_dist.get(1, 0)),    # 保持足够样本量
                2: min(150, target_dist.get(2, 0)),    # 保持足够样本量
                3: min(100, target_dist.get(3, 0))     # 保持足够样本量
            }
            print("测试模式：使用智能采样保持数据代表性")
        elif self.fast_mode:
            # 快速模式：分层采样保持分布
            sample_sizes = {
                1: min(1000, target_dist.get(1, 0)),   # 分层采样
                2: min(500, target_dist.get(2, 0)),    # 分层采样
                3: min(300, target_dist.get(3, 0))     # 分层采样
            }
            print("快速模式：使用分层采样保持数据分布")
        else:
            # 正常模式：更平衡的采样策略
            if total_samples < 50000:
                sample_sizes = {
                    1: min(8000, target_dist.get(1, 0)),   # 增加样本量
                    2: min(4000, target_dist.get(2, 0)),   # 增加样本量
                    3: min(3000, target_dist.get(3, 0))    # 增加样本量
                }
            elif total_samples < 200000:
                sample_sizes = {
                    1: min(15000, target_dist.get(1, 0)),  # 增加样本量
                    2: min(8000, target_dist.get(2, 0)),   # 增加样本量
                    3: min(6000, target_dist.get(3, 0))    # 增加样本量
                }
            else:
                sample_sizes = {
                    1: min(25000, target_dist.get(1, 0)),  # 增加样本量
                    2: min(12000, target_dist.get(2, 0)),  # 增加样本量
                    3: min(8000, target_dist.get(3, 0))    # 增加样本量
                }

        # 分层采样
        print("进行分层采样...")
        sampled_dfs = []
        classes_to_sample = [class_id for class_id, sample_size in sample_sizes.items() if sample_size > 0]
        
        if classes_to_sample:
            self._init_progress(len(classes_to_sample), "分层采样")
            
            for i, class_id in enumerate(classes_to_sample):
                sample_size = sample_sizes[class_id]
                class_data = self.df[self.df[target_col] == class_id]
                if len(class_data) > sample_size:
                    sampled_class = class_data.sample(n=sample_size, random_state=42)
                else:
                    sampled_class = class_data
                sampled_dfs.append(sampled_class)
                
                # 更新进度
                self._update_progress(i + 1, extra_info=f"类别 {class_id}: {len(sampled_class)} 样本")
            
            self._finish_progress(success=True)

        # 合并采样后的数据
        if sampled_dfs:
            self.df = pd.concat(sampled_dfs, ignore_index=True)
            self.df = self.df.sample(frac=1, random_state=42).reset_index(drop=True)
        else:
            print("警告: 没有有效样本，使用原始数据")

        print(f"\n采样后数据形状: {self.df.shape}")

        # 分离特征和目标变量
        target_col = self.column_mapping['target']
        self.y = self.df[target_col]
        self.X = self.df.drop(target_col, axis=1)
        self.feature_names = list(self.X.columns)
        
        # 修复标签编码：将[1,2,3]转换为[0,1,2]
        print("修复标签编码...")
        unique_labels = sorted(self.y.unique())
        print(f"原始标签: {unique_labels}")
        
        if set(unique_labels) == {1, 2, 3}:
            # 将[1,2,3]映射为[0,1,2]
            self.label_mapping = {1: 0, 2: 1, 3: 2}
            self.y = self.y.map(self.label_mapping)
            print(f"转换后标签: {sorted(self.y.unique())}")
            print("✓ 标签编码修复完成")
        else:
            print("⚠️ 标签格式不符合预期，使用原始标签")
            self.label_mapping = None

        # 数值列降精度以节省内存
        try:
            num_cols = self.df.select_dtypes(include=[np.number]).columns
            self.df[num_cols] = self.df[num_cols].astype('float32')
        except Exception:
            pass

        return self.X, self.y

    def advanced_feature_engineering(self):
        """高级特征工程"""
        print("\n" + "=" * 60)
        print("步骤2: 高级特征工程")
        print("=" * 60)

        # 初始化特征工程进度
        # 估算特征工程步骤数（基于实际处理步骤）
        estimated_steps = 50  # 特征工程大约需要50个步骤
        self._init_progress(estimated_steps, "特征工程")
        
        X_engineered = self.X.copy()
        current_step = 0
        
        # 辅助函数：获取列名
        def get_col_name(key):
            col_name = self.column_mapping.get(key, None)
            # 确保返回的是字符串类型或None
            if col_name is not None:
                try:
                    # 尝试转换为字符串
                    col_name = str(col_name)
                    # 检查是否为空字符串
                    if not col_name or col_name == 'None':
                        return None
                except:
                    return None
            return col_name

        # 1. 周期性特征变换
        print("创建周期性特征...")
        current_step += 3  # 周期性特征
        self._update_progress(current_step, extra_info="周期性特征")

        # 月份周期性特征
        month_col = get_col_name('month')
        if month_col and month_col in X_engineered.columns:
            X_engineered['month_sin'] = np.sin(2 * np.pi * X_engineered[month_col] / 12)
            X_engineered['month_cos'] = np.cos(2 * np.pi * X_engineered[month_col] / 12)

        # 星期周期性特征
        day_week_col = get_col_name('day_week')
        if day_week_col and day_week_col in X_engineered.columns:
            X_engineered['day_sin'] = np.sin(2 * np.pi * X_engineered[day_week_col] / 7)
            X_engineered['day_cos'] = np.cos(2 * np.pi * X_engineered[day_week_col] / 7)
            
            # 添加"是否工作日"特征（周一到周五为工作日，周六日为非工作日）
            # DAY_WEEK: 1=周一, 2=周二, ..., 7=周日
            X_engineered['is_weekday'] = ((X_engineered[day_week_col] >= 1) & (X_engineered[day_week_col] <= 5)).astype(int)
            print(f"  创建 '是否工作日' 特征: 工作日={X_engineered['is_weekday'].sum()}, 非工作日={len(X_engineered) - X_engineered['is_weekday'].sum()}")

        # 小时周期性特征
        hour_col = get_col_name('hour')
        if hour_col and hour_col in X_engineered.columns:
            X_engineered['hour_sin'] = np.sin(2 * np.pi * X_engineered[hour_col] / 24)
            X_engineered['hour_cos'] = np.cos(2 * np.pi * X_engineered[hour_col] / 24)

        # 2. 特征组合和交互
        print("创建特征组合...")
        current_step += 5  # 特征组合
        self._update_progress(current_step, extra_info="特征组合")

        # 时间相关组合
        weather_col = get_col_name('weather')
        lgt_cond_col = get_col_name('lgt_cond')
        # 注意: month_col, day_week_col 已在上面周期性特征部分定义，无需重复定义
        
        if month_col and weather_col and month_col in X_engineered.columns and weather_col in X_engineered.columns:
            X_engineered['season_weather'] = X_engineered[month_col] * X_engineered[weather_col]
        if day_week_col and hour_col and day_week_col in X_engineered.columns and hour_col in X_engineered.columns:
            X_engineered['day_hour'] = X_engineered[day_week_col] * X_engineered[hour_col]
        if hour_col and lgt_cond_col and hour_col in X_engineered.columns and lgt_cond_col in X_engineered.columns:
            X_engineered['time_light'] = X_engineered[hour_col] * X_engineered[lgt_cond_col]

        # 道路相关组合
        vspd_lim_col = get_col_name('vspd_lim')
        vnum_lan_col = get_col_name('vnum_lan')
        valign_col = get_col_name('valign')
        vprofile_col = get_col_name('vprofile')
        int_hwy_col = get_col_name('int_hwy')
        vtrafcon_col = get_col_name('vtrafcon')
        
        if vspd_lim_col and vnum_lan_col and vspd_lim_col in X_engineered.columns and vnum_lan_col in X_engineered.columns:
            X_engineered['road_speed'] = X_engineered[vspd_lim_col] * X_engineered[vnum_lan_col]
        if valign_col and vprofile_col and valign_col in X_engineered.columns and vprofile_col in X_engineered.columns:
            X_engineered['road_align_profile'] = X_engineered[valign_col] * X_engineered[vprofile_col]
        if int_hwy_col and vspd_lim_col and int_hwy_col in X_engineered.columns and vspd_lim_col in X_engineered.columns:
            X_engineered['highway_speed'] = X_engineered[int_hwy_col] * X_engineered[vspd_lim_col]
        if vtrafcon_col and vspd_lim_col and vtrafcon_col in X_engineered.columns and vspd_lim_col in X_engineered.columns:
            X_engineered['road_control'] = X_engineered[vtrafcon_col] * X_engineered[vspd_lim_col]

        # 车辆相关组合
        mod_year_col = get_col_name('mod_year')
        body_typ_col = get_col_name('body_typ')
        rollover_col = get_col_name('rollover')
        speedrel_col = get_col_name('speedrel')
        alcohol_col = get_col_name('alcohol')
        
        # 新增特征相关组合
        age_col = get_col_name('age')
        gender_col = get_col_name('gender')
        crash_type_col = get_col_name('crash_type')
        restraint_col = get_col_name('restraint')
        
        if rollover_col and speedrel_col and rollover_col in X_engineered.columns and speedrel_col in X_engineered.columns:
            X_engineered['rollover_speed'] = X_engineered[rollover_col] * X_engineered[speedrel_col]
        if alcohol_col and speedrel_col and alcohol_col in X_engineered.columns and speedrel_col in X_engineered.columns:
            X_engineered['alcohol_speed'] = X_engineered[alcohol_col] * X_engineered[speedrel_col]

        # 新增特征交互组合
        if gender_col and crash_type_col and gender_col in X_engineered.columns and crash_type_col in X_engineered.columns:
            X_engineered['gender_crash_type'] = X_engineered[gender_col] * X_engineered[crash_type_col]
        if age_col and restraint_col and age_col in X_engineered.columns and restraint_col in X_engineered.columns:
            X_engineered['age_restraint'] = X_engineered[age_col] * X_engineered[restraint_col]

        # 环境相关组合
        if lgt_cond_col and weather_col and lgt_cond_col in X_engineered.columns and weather_col in X_engineered.columns:
            X_engineered['light_weather'] = X_engineered[lgt_cond_col] * X_engineered[weather_col]
        
        urbanicity_col = get_col_name('urbanicity')
        if urbanicity_col and int_hwy_col and urbanicity_col in X_engineered.columns and int_hwy_col in X_engineered.columns:
            X_engineered['urban_highway'] = X_engineered[urbanicity_col] * X_engineered[int_hwy_col]
        
        wrk_zone_col = get_col_name('wrk_zone')
        if wrk_zone_col and weather_col and wrk_zone_col in X_engineered.columns and weather_col in X_engineered.columns:
            X_engineered['work_zone_weather'] = X_engineered[wrk_zone_col] * X_engineered[weather_col]

        # 3. 高级特征工程
        print("创建高级特征...")
        current_step += 10  # 高级特征
        self._update_progress(current_step, extra_info="高级特征")

        # 3.1 多项式特征（重要特征）
        important_features = ['vspd_lim', 'vnum_lan', 'mod_year', 'hour', 'weather', 'lgt_cond', 'age', 'crash_type']
        for i, feature_key in enumerate(important_features):
            feature_col = get_col_name(feature_key)
            if feature_col and feature_col in X_engineered.columns:
                # 使用GPU加速计算（如果可用）
                if self.use_cupy:
                    try:
                        import cupy as cp
                        data_gpu = cp.asarray(X_engineered[feature_col].values)
                        X_engineered[f'{feature_col}_squared'] = cp.asnumpy(data_gpu ** 2)
                        X_engineered[f'{feature_col}_cubed'] = cp.asnumpy(data_gpu ** 3)
                        X_engineered[f'{feature_col}_sqrt'] = cp.asnumpy(cp.sqrt(cp.abs(data_gpu) + 1))
                    except:
                        # 回退到CPU计算
                        X_engineered[f'{feature_col}_squared'] = X_engineered[feature_col] ** 2
                        X_engineered[f'{feature_col}_cubed'] = X_engineered[feature_col] ** 3
                        X_engineered[f'{feature_col}_sqrt'] = np.sqrt(np.abs(X_engineered[feature_col]) + 1)
                else:
                    X_engineered[f'{feature_col}_squared'] = X_engineered[feature_col] ** 2
                    X_engineered[f'{feature_col}_cubed'] = X_engineered[feature_col] ** 3
                    X_engineered[f'{feature_col}_sqrt'] = np.sqrt(np.abs(X_engineered[feature_col]) + 1)
            
            # 更新进度 - 每处理一个特征更新一次
            current_step += 1
            if i % 2 == 0:  # 每处理2个特征显示一次进度
                self._update_progress(current_step, extra_info=f"多项式特征 {feature_key}")

        # 3.2 分箱特征（将连续变量转换为分类变量）
        print("创建分箱特征...")
        continuous_features = ['vspd_lim', 'vnum_lan', 'mod_year', 'hour', 'age']
        for i, feature_key in enumerate(continuous_features):
            feature_col = get_col_name(feature_key)
            if feature_col and feature_col in X_engineered.columns:
                try:
                    # 等宽分箱
                    X_engineered[f'{feature_col}_bin'] = pd.cut(X_engineered[feature_col], bins=5, labels=False)
                    # 处理分箱产生的NaN值
                    X_engineered[f'{feature_col}_bin'] = X_engineered[f'{feature_col}_bin'].fillna(0)
                except Exception as e:
                    print(f"  等宽分箱失败 {feature_col}: {e}")
                    X_engineered[f'{feature_col}_bin'] = 0
                
                try:
                    # 等频分箱
                    X_engineered[f'{feature_col}_qbin'] = pd.qcut(X_engineered[feature_col], q=5, labels=False, duplicates='drop')
                    # 处理分箱产生的NaN值
                    X_engineered[f'{feature_col}_qbin'] = X_engineered[f'{feature_col}_qbin'].fillna(0)
                except Exception as e:
                    print(f"  等频分箱失败 {feature_col}: {e}")
                    X_engineered[f'{feature_col}_qbin'] = 0
            
            # 更新进度
            current_step += 1
            if i % 2 == 0:  # 每处理2个特征显示一次进度
                self._update_progress(current_step, extra_info=f"分箱特征 {feature_key}")

        # 3.3 统计特征（滑动窗口统计）- 仅在非测试模式下创建
        if not self.test_mode:  # 测试模式跳过统计特征以提升速度
            print("创建统计特征...")
            if len(X_engineered) > 1000:  # 只在数据量足够时创建统计特征
                for i, feature_key in enumerate(['vspd_lim', 'vnum_lan', 'hour']):
                    feature_col = get_col_name(feature_key)
                    if feature_col and feature_col in X_engineered.columns:
                        try:
                            # 滚动统计特征
                            window_size = min(100, len(X_engineered) // 10)
                            X_engineered[f'{feature_col}_rolling_mean'] = X_engineered[feature_col].rolling(window=window_size, min_periods=1).mean()
                            X_engineered[f'{feature_col}_rolling_std'] = X_engineered[feature_col].rolling(window=window_size, min_periods=1).std()
                            X_engineered[f'{feature_col}_rolling_max'] = X_engineered[feature_col].rolling(window=window_size, min_periods=1).max()
                            X_engineered[f'{feature_col}_rolling_min'] = X_engineered[feature_col].rolling(window=window_size, min_periods=1).min()
                            
                            # 处理滚动统计产生的NaN值
                            for stat_col in [f'{feature_col}_rolling_mean', f'{feature_col}_rolling_std', 
                                           f'{feature_col}_rolling_max', f'{feature_col}_rolling_min']:
                                if stat_col in X_engineered.columns:
                                    X_engineered[stat_col] = X_engineered[stat_col].fillna(X_engineered[stat_col].mean())
                        except Exception as e:
                            print(f"  滚动统计失败 {feature_col}: {e}")
                            continue
                    
                    # 更新进度
                    current_step += 1
                    self._update_progress(current_step, extra_info=f"统计特征 {feature_key}")
        else:
            print("测试模式：跳过统计特征以提升速度")

        # 3.4 交互特征（更多有意义的组合）
        print("创建高级交互特征...")
        
        # 时间-环境交互（使用之前已定义的变量）
        # 新增特征交互（使用之前已定义的变量）
        
        if hour_col and weather_col and hour_col in X_engineered.columns and weather_col in X_engineered.columns:
            try:
                X_engineered['hour_weather_ratio'] = X_engineered[hour_col] / (X_engineered[weather_col] + 1)
                X_engineered['hour_weather_product'] = X_engineered[hour_col] * X_engineered[weather_col]
                # 处理除零产生的无穷大值
                X_engineered['hour_weather_ratio'] = X_engineered['hour_weather_ratio'].replace([np.inf, -np.inf], 0)
            except Exception as e:
                print(f"  时间-天气交互特征创建失败: {e}")
                X_engineered['hour_weather_ratio'] = 0
                X_engineered['hour_weather_product'] = 0
        
        if hour_col and lgt_cond_col and hour_col in X_engineered.columns and lgt_cond_col in X_engineered.columns:
            X_engineered['hour_light_interaction'] = X_engineered[hour_col] * X_engineered[lgt_cond_col]
            X_engineered['night_driving_risk'] = ((X_engineered[hour_col] >= 18) | (X_engineered[hour_col] <= 6)).astype(int) * X_engineered[lgt_cond_col]
        
        # 道路-车辆交互（使用之前已定义的变量）
        
        if vspd_lim_col and vnum_lan_col and vspd_lim_col in X_engineered.columns and vnum_lan_col in X_engineered.columns:
            try:
                X_engineered['road_capacity'] = X_engineered[vspd_lim_col] * X_engineered[vnum_lan_col]
                X_engineered['speed_lane_ratio'] = X_engineered[vspd_lim_col] / (X_engineered[vnum_lan_col] + 1)
                # 处理除零产生的无穷大值
                X_engineered['speed_lane_ratio'] = X_engineered['speed_lane_ratio'].replace([np.inf, -np.inf], 0)
            except Exception as e:
                print(f"  道路-车辆交互特征创建失败: {e}")
                X_engineered['road_capacity'] = 0
                X_engineered['speed_lane_ratio'] = 0
        
        if mod_year_col and body_typ_col and mod_year_col in X_engineered.columns and body_typ_col in X_engineered.columns:
            X_engineered['vehicle_age_type_interaction'] = X_engineered[mod_year_col] * X_engineered[body_typ_col]
            X_engineered['old_vehicle_risk'] = (X_engineered[mod_year_col] < 2000).astype(int) * X_engineered[body_typ_col]
        
        # 新增特征的高级交互
        if age_col and gender_col and age_col in X_engineered.columns and gender_col in X_engineered.columns:
            X_engineered['age_gender_risk'] = X_engineered[age_col] * X_engineered[gender_col]
            X_engineered['young_driver_risk'] = ((X_engineered[age_col] < 25) & (X_engineered[gender_col] == 1)).astype(int)
        
        if age_col and crash_type_col and age_col in X_engineered.columns and crash_type_col in X_engineered.columns:
            X_engineered['age_crash_severity'] = X_engineered[age_col] * X_engineered[crash_type_col]
            X_engineered['elderly_crash_risk'] = ((X_engineered[age_col] > 65) & (X_engineered[crash_type_col] >= 2)).astype(int)
        
        if restraint_col and crash_type_col and restraint_col in X_engineered.columns and crash_type_col in X_engineered.columns:
            X_engineered['restraint_crash_severity'] = X_engineered[restraint_col] * X_engineered[crash_type_col]
            X_engineered['unrestrained_crash_risk'] = ((X_engineered[restraint_col] == 0) & (X_engineered[crash_type_col] >= 2)).astype(int)

        # 3.5 风险评分特征
        print("创建风险评分特征...")
        
        # 时间风险评分
        if hour_col and hour_col in X_engineered.columns:
            # 根据时间创建风险评分（夜间和高峰时段风险更高）
            hour_risk = np.where(
                (X_engineered[hour_col] >= 22) | (X_engineered[hour_col] <= 5), 3,  # 夜间高风险
                np.where(
                    (X_engineered[hour_col] >= 7) & (X_engineered[hour_col] <= 9) | 
                    (X_engineered[hour_col] >= 17) & (X_engineered[hour_col] <= 19), 2,  # 高峰时段中风险
                    1  # 其他时间低风险
                )
            )
            X_engineered['time_risk_score'] = hour_risk
        
        # 天气风险评分
        if weather_col and weather_col in X_engineered.columns:
            weather_risk = np.where(
                X_engineered[weather_col] >= 3, 3,  # 恶劣天气高风险
                np.where(X_engineered[weather_col] == 2, 2, 1)  # 一般天气中风险，好天气低风险
            )
            X_engineered['weather_risk_score'] = weather_risk
        
        # 综合风险评分
        if 'time_risk_score' in X_engineered.columns and 'weather_risk_score' in X_engineered.columns:
            X_engineered['comprehensive_risk_score'] = X_engineered['time_risk_score'] + X_engineered['weather_risk_score']
        
        # 3.6 高级特征工程（提升准确率）
        print("创建高级特征工程...")
        
        # 道路复杂度特征
        if vspd_lim_col and vnum_lan_col and vspd_lim_col in X_engineered.columns and vnum_lan_col in X_engineered.columns:
            X_engineered['road_complexity'] = X_engineered[vspd_lim_col] / (X_engineered[vnum_lan_col] + 1)
            X_engineered['high_speed_road'] = (X_engineered[vspd_lim_col] > 60).astype(int)
            X_engineered['multi_lane_road'] = (X_engineered[vnum_lan_col] > 2).astype(int)
        
        # 时间模式特征
        if hour_col and hour_col in X_engineered.columns:
            X_engineered['rush_hour'] = ((X_engineered[hour_col] >= 7) & (X_engineered[hour_col] <= 9) | 
                                       (X_engineered[hour_col] >= 17) & (X_engineered[hour_col] <= 19)).astype(int)
            X_engineered['night_time'] = ((X_engineered[hour_col] >= 22) | (X_engineered[hour_col] <= 5)).astype(int)
            X_engineered['weekend_risk'] = ((X_engineered[hour_col] >= 20) | (X_engineered[hour_col] <= 6)).astype(int)
        
        # 车辆年龄风险特征
        if mod_year_col and mod_year_col in X_engineered.columns:
            current_year = 2024  # 假设当前年份
            X_engineered['vehicle_age'] = current_year - X_engineered[mod_year_col]
            X_engineered['old_vehicle'] = (X_engineered['vehicle_age'] > 15).astype(int)
            X_engineered['very_old_vehicle'] = (X_engineered['vehicle_age'] > 20).astype(int)
        
        # 新增特征的风险评分
        if age_col and age_col in X_engineered.columns:
            # 年龄风险评分（年轻和老年驾驶员风险更高）
            age_risk = np.where(
                (X_engineered[age_col] < 25) | (X_engineered[age_col] > 65), 3,  # 高风险年龄
                np.where((X_engineered[age_col] < 30) | (X_engineered[age_col] > 60), 2, 1)  # 中风险年龄
            )
            X_engineered['age_risk_score'] = age_risk
        
        # 性别-年龄交互风险
        if gender_col and age_col and gender_col in X_engineered.columns and age_col in X_engineered.columns:
            X_engineered['gender_age_risk'] = X_engineered[gender_col] * X_engineered[age_col]
        
        # 碰撞类型风险评分
        if crash_type_col and crash_type_col in X_engineered.columns:
            crash_risk = np.where(
                X_engineered[crash_type_col] >= 3, 3,  # 严重碰撞类型
                np.where(X_engineered[crash_type_col] == 2, 2, 1)  # 一般碰撞类型
            )
            X_engineered['crash_type_risk_score'] = crash_risk
        
        # 约束装置使用风险
        if restraint_col and restraint_col in X_engineered.columns:
            restraint_risk = np.where(
                X_engineered[restraint_col] == 0, 3,  # 未使用约束装置高风险
                np.where(X_engineered[restraint_col] == 1, 1, 2)  # 正确使用低风险
            )
            X_engineered['restraint_risk_score'] = restraint_risk
        
        # 环境风险组合
        if weather_col and lgt_cond_col and weather_col in X_engineered.columns and lgt_cond_col in X_engineered.columns:
            X_engineered['poor_visibility'] = ((X_engineered[weather_col] >= 3) | (X_engineered[lgt_cond_col] >= 3)).astype(int)
            X_engineered['extreme_conditions'] = ((X_engineered[weather_col] >= 4) & (X_engineered[lgt_cond_col] >= 4)).astype(int)
        
        # 道路类型风险
        if int_hwy_col and int_hwy_col in X_engineered.columns:
            X_engineered['highway_risk'] = (X_engineered[int_hwy_col] == 1).astype(int)
        
        # 工作区域风险
        if wrk_zone_col and wrk_zone_col in X_engineered.columns:
            X_engineered['work_zone_risk'] = (X_engineered[wrk_zone_col] == 1).astype(int)
        
        # 酒精相关风险
        if alcohol_col and alcohol_col in X_engineered.columns:
            X_engineered['alcohol_risk'] = (X_engineered[alcohol_col] >= 2).astype(int)
        
        # 超速相关风险
        if speedrel_col and speedrel_col in X_engineered.columns:
            X_engineered['speeding_risk'] = (X_engineered[speedrel_col] >= 2).astype(int)
        
        # 翻车风险
        if rollover_col and rollover_col in X_engineered.columns:
            X_engineered['rollover_risk'] = (X_engineered[rollover_col] == 1).astype(int)

        # 4. 对数变换
        print("进行对数变换...")
        log_features = ['mod_year']
        for feature_key in log_features:
            feature_col = get_col_name(feature_key)
            if feature_col and feature_col in X_engineered.columns:
                X_engineered[f'{feature_col}_log'] = np.log1p(X_engineered[feature_col])

        # 5. 数据清理和验证 - 优化内存使用
        print("进行数据清理和验证...")
        
        # 内存优化：转换数据类型
        print("优化内存使用...")
        for col in X_engineered.columns:
            if X_engineered[col].dtype == 'float64':
                X_engineered[col] = X_engineered[col].astype('float32')
            elif X_engineered[col].dtype == 'int64':
                X_engineered[col] = X_engineered[col].astype('int32')
        
        # 处理NaN值
        print("处理NaN值...")
        nan_count = X_engineered.isnull().sum().sum()
        if nan_count > 0:
            print(f"发现 {nan_count} 个NaN值，正在处理...")
            X_engineered = X_engineered.fillna(0)
        
        # 处理无穷大值
        print("处理无穷大值...")
        X_engineered = X_engineered.replace([np.inf, -np.inf], 0)
        
        # 确保所有列都是数值类型
        print("确保数据类型正确...")
        for col in X_engineered.columns:
            if X_engineered[col].dtype == 'object':
                try:
                    X_engineered[col] = pd.to_numeric(X_engineered[col], errors='coerce')
                    X_engineered[col] = X_engineered[col].fillna(0)
                except:
                    print(f"删除无法转换的列: {col}")
                    X_engineered = X_engineered.drop(col, axis=1)
        
        # 最终验证
        print("最终数据验证...")
        print(f"数据形状: {X_engineered.shape}")
        print(f"NaN值数量: {X_engineered.isnull().sum().sum()}")
        print(f"无穷大值数量: {np.isinf(X_engineered.select_dtypes(include=[np.number])).sum().sum()}")
        print(f"内存使用: {X_engineered.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        # 6. 智能特征选择
        print("进行智能特征选择...")

        # 根据模式调整特征数量 - 增加特征数量提升性能
        if self.test_mode:
            max_features = min(25, X_engineered.shape[1])  # 测试模式：25个特征（提升准确率）
            print("测试模式：使用25个特征（提升准确率）")
        elif self.fast_mode:
            max_features = min(60, X_engineered.shape[1])  # 快速模式：60个特征（提升准确率）
            print("快速模式：使用60个特征（提升准确率）")
        else:
            max_features = min(100, X_engineered.shape[1])  # 正常模式：100个特征
        
        # 方法1：F检验（快速）
        print("使用F检验选择特征...")
        selector_f = SelectKBest(score_func=f_classif, k=min(max_features, X_engineered.shape[1]))
        selector_f.fit_transform(X_engineered, self.y)
        selected_features_f = X_engineered.columns[selector_f.get_support()].tolist()
        f_scores = selector_f.scores_

        # 方法2：互信息选择
        print("使用互信息选择特征...")
        from sklearn.feature_selection import mutual_info_classif
        mi_scores = mutual_info_classif(X_engineered, self.y, random_state=42)
        mi_indices = np.argsort(mi_scores)[-max_features:]
        selected_features_mi = X_engineered.columns[mi_indices].tolist()

        # 方法3：基于模型的特征选择（XGBoost）- 优化速度
        print("使用XGBoost选择特征...")
        try:
            # 使用更少的树和并行处理
            xgb_selector = XGBClassifier(
                n_estimators=20,  # 减少树的数量
                max_depth=4,      # 减少深度
                random_state=42, 
                verbosity=0,
                n_jobs=-1         # 启用并行
            )
            selector_xgb = SelectFromModel(xgb_selector, max_features=max_features)
            selector_xgb.fit_transform(X_engineered, self.y)
            selected_features_xgb = X_engineered.columns[selector_xgb.get_support()].tolist()
        except:
            selected_features_xgb = selected_features_f

        # 方法4：递归特征消除 - 优化速度
        print("使用递归特征消除...")
        try:
            from sklearn.feature_selection import RFE
            # 使用更简单的估计器
            rf_estimator = RandomForestClassifier(
                n_estimators=10,  # 大幅减少树的数量
                max_depth=5,      # 减少深度
                random_state=42, 
                n_jobs=-1
            )
            selector_rfe = RFE(rf_estimator, n_features_to_select=max_features, step=2)  # 增加步长
            selector_rfe.fit_transform(X_engineered, self.y)
            selected_features_rfe = X_engineered.columns[selector_rfe.get_support()].tolist()
        except:
            selected_features_rfe = selected_features_f

        # 智能特征合并策略
        print("智能合并特征选择结果...")
        
        # 计算特征重要性得分
        feature_scores = {}
        for feature in X_engineered.columns:
            score = 0
            if feature in selected_features_f:
                score += 1
            if feature in selected_features_mi:
                score += 1
            if feature in selected_features_xgb:
                score += 1
            if feature in selected_features_rfe:
                score += 1
            feature_scores[feature] = score

        # 按得分排序选择特征
        sorted_features = sorted(feature_scores.items(), key=lambda x: x[1], reverse=True)
        all_selected = [feature for feature, score in sorted_features[:max_features]]
        
        # 确保包含最重要的基础特征
        essential_features = ['vspd_lim', 'vnum_lan', 'hour', 'weather', 'lgt_cond', 'mod_year', 'age', 'gender', 'crash_type', 'restraint', 'is_weekday', 'body_typ', 'rollover', 'speedrel', 'alcohol', 'int_hwy', 'valign', 'vprofile']
        for feature_key in essential_features:
            feature_col = get_col_name(feature_key)
            if feature_col and feature_col not in all_selected and feature_col in X_engineered.columns:
                all_selected.append(feature_col)
        if len(all_selected) > max_features:
            all_selected = all_selected[:-1]  # 移除最后一个特征
        
        print(f"F检验选择了 {len(selected_features_f)} 个特征")
        print(f"互信息选择了 {len(selected_features_mi)} 个特征")
        print(f"XGBoost选择了 {len(selected_features_xgb)} 个特征")
        print(f"递归消除选择了 {len(selected_features_rfe)} 个特征")
        print(f"最终选择了 {len(all_selected)} 个特征")

        # 显示最重要的特征
        print("Top 10 最重要特征:")
        for i, (feature, score) in enumerate(sorted_features[:10]):
            print(f"  {i+1}. {feature} (得分: {score})")

        # 处理NaN值
        print("处理NaN值...")
        
        # 检查NaN值
        nan_count = X_engineered.isnull().sum().sum()
        if nan_count > 0:
            print(f"发现 {nan_count} 个NaN值，正在处理...")
            
            # 显示有NaN值的列
            nan_columns = X_engineered.columns[X_engineered.isnull().any()].tolist()
            print(f"包含NaN值的列: {nan_columns}")
            
            # 处理NaN值
            for col in X_engineered.columns:
                if X_engineered[col].isnull().any():
                    if X_engineered[col].dtype in ['object', 'category']:
                        # 分类变量用众数填充
                        mode_value = X_engineered[col].mode()
                        if len(mode_value) > 0:
                            X_engineered[col] = X_engineered[col].fillna(mode_value[0])
                        else:
                            X_engineered[col] = X_engineered[col].fillna(0)
                    else:
                        # 数值变量用中位数填充
                        median_value = X_engineered[col].median()
                        if pd.isna(median_value):
                            # 如果中位数也是NaN，用0填充
                            X_engineered[col] = X_engineered[col].fillna(0)
                        else:
                            X_engineered[col] = X_engineered[col].fillna(median_value)
        
        # 再次检查NaN值
        nan_count_after = X_engineered.isnull().sum().sum()
        if nan_count_after > 0:
            print(f"⚠️ 仍有 {nan_count_after} 个NaN值，使用0填充...")
            X_engineered = X_engineered.fillna(0)
        
        print("✅ NaN值处理完成")
        
        # 处理无穷大值
        print("处理无穷大值...")
        X_engineered = X_engineered.replace([np.inf, -np.inf], np.nan)
        X_engineered = X_engineered.fillna(0)
        print("✅ 无穷大值处理完成")
        
        # 数据验证
        print("进行数据验证...")
        
        # 检查数据类型
        for col in X_engineered.columns:
            if X_engineered[col].dtype == 'object':
                print(f"⚠️ 列 {col} 包含非数值数据，尝试转换...")
                try:
                    X_engineered[col] = pd.to_numeric(X_engineered[col], errors='coerce')
                    X_engineered[col] = X_engineered[col].fillna(0)
                except:
                    print(f"❌ 无法转换列 {col}，将删除该列")
                    X_engineered = X_engineered.drop(col, axis=1)
        
        # 确保所有列都是数值类型
        X_engineered = X_engineered.select_dtypes(include=[np.number])
        
        # 更新特征选择
        available_features = [f for f in all_selected if f in X_engineered.columns]
        if len(available_features) < len(all_selected):
            print(f"⚠️ 移除了 {len(all_selected) - len(available_features)} 个无效特征")
        
        # 更新特征矩阵
        self.X = X_engineered[available_features]
        self.feature_names = available_features

        # 完成特征工程进度
        self._finish_progress(success=True)
        
        print("特征工程完成!")
        print(f"最终特征数量: {len(self.feature_names)}")
        print(f"数据形状: {self.X.shape}")
        print(f"数据类型: {self.X.dtypes.value_counts().to_dict()}")

        return self.X

    def handle_class_imbalance(self):
        """处理类别不平衡"""
        print("\n" + "=" * 60)
        print("步骤3: 处理类别不平衡")
        print("=" * 60)

        # 改进数据划分策略，确保分布一致
        print("改进数据划分策略...")
        
        # 使用分层抽样确保类别分布一致
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, 
            test_size=0.2, 
            random_state=42, 
            stratify=self.y,
            shuffle=True  # 确保数据被打乱
        )
        
        # 验证训练集和测试集的分布
        train_dist = self.y_train.value_counts().sort_index()
        test_dist = self.y_test.value_counts().sort_index()
        
        print("训练集类别分布:")
        for idx, count in train_dist.items():
            print(f"  类别{idx}: {count} ({count/len(self.y_train)*100:.2f}%)")
        
        print("测试集类别分布:")
        for idx, count in test_dist.items():
            print(f"  类别{idx}: {count} ({count/len(self.y_test)*100:.2f}%)")
        
        # 检查分布是否一致
        train_ratios = train_dist / len(self.y_train)
        test_ratios = test_dist / len(self.y_test)
        distribution_diff = abs(train_ratios - test_ratios).max()
        
        if distribution_diff > 0.05:  # 如果分布差异超过5%
            print(f"⚠️ 警告: 训练集和测试集分布差异较大 ({distribution_diff:.3f})")
            print("重新划分数据...")
            # 重新划分
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                self.X, self.y, 
                test_size=0.2, 
                random_state=123,  # 使用不同的随机种子
                stratify=self.y,
                shuffle=True
            )
            print("数据重新划分完成")
        else:
            print(f"✓ 训练集和测试集分布一致 (差异: {distribution_diff:.3f})")

        print("原始训练集类别分布:")
        train_dist = self.y_train.value_counts().sort_index()
        for idx, count in train_dist.items():
            risk_name = ['未知风险', '低风险(轻伤)', '中风险(重伤)', '高风险(死亡)'][int(idx)]
            print(f"  {idx}: {count} ({count/len(self.y_train)*100:.2f}%) - {risk_name}")

        # 改进类别平衡策略
        print("改进类别平衡策略...")
        
        # 检查类别分布
        class_counts = self.y_train.value_counts().sort_index()
        min_class_count = class_counts.min()
        max_class_count = class_counts.max()
        imbalance_ratio = max_class_count / min_class_count
        
        print(f"类别不平衡比例: {imbalance_ratio:.2f}")
        
        if imbalance_ratio > 10:  # 如果严重不平衡
            print("检测到严重类别不平衡，使用SMOTEENN...")
            try:
                # 使用更保守的SMOTEENN参数
                smote_enn = SMOTEENN(
                    random_state=42,
                    smote=SMOTE(random_state=42, k_neighbors=3),  # 减少邻居数
                    enn=EditedNearestNeighbours(n_neighbors=3)    # 减少邻居数
                )
                self.X_train_balanced, self.y_train_balanced = smote_enn.fit_resample(self.X_train, self.y_train)

                print("\n平衡后训练集类别分布:")
                balanced_dist = pd.Series(self.y_train_balanced).value_counts().sort_index()
                for idx, count in balanced_dist.items():
                    risk_name = ['未知风险', '低风险(轻伤)', '中风险(重伤)', '高风险(死亡)'][int(idx)]
                    print(f"  {idx}: {count} ({count/len(self.y_train_balanced)*100:.2f}%) - {risk_name}")
                    
            except Exception as e:
                print(f"SMOTEENN失败，使用SMOTE: {e}")
                try:
                    smote = SMOTE(random_state=42, k_neighbors=3)
                    self.X_train_balanced, self.y_train_balanced = smote.fit_resample(self.X_train, self.y_train)
                    print("使用SMOTE完成类别平衡")
                except Exception as e2:
                    print(f"SMOTE也失败，使用原始数据: {e2}")
                    self.X_train_balanced, self.y_train_balanced = self.X_train, self.y_train
        else:
            print("类别不平衡不严重，使用原始数据")
            self.X_train_balanced, self.y_train_balanced = self.X_train, self.y_train

        # 标准化特征
        print("进行特征标准化...")
        self.X_train_scaled = self.scaler.fit_transform(self.X_train_balanced)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        # 统一为 float32 降低内存占用
        try:
            self.X_train_scaled = self.X_train_scaled.astype('float32')
            self.X_test_scaled = self.X_test_scaled.astype('float32')
        except Exception:
            pass
        
        # GPU加速：将数据转移到GPU进行特征工程加速
        if self.use_cupy:
            print("🚀 将数据转移到GPU进行特征工程加速...")
            try:
                self.X_train_scaled = self._to_gpu(self.X_train_scaled)
                self.X_test_scaled = self._to_gpu(self.X_test_scaled)
                print(f"✓ 数据已转移到GPU，训练集形状: {self.X_train_scaled.shape}")
                print("💡 GPU将用于特征工程加速，模型训练时将转换回NumPy")
            except Exception as e:
                print(f"⚠️ GPU数据转移失败，使用CPU: {e}")
                self.use_cupy = False

        # 统一初始化标签编码器，供后续模型与集成使用
        try:
            self.label_encoder = LabelEncoder().fit(self.y_train_balanced)
        except Exception:
            pass

        # 确保数据是NumPy数组格式（兼容scikit-learn等库）
        print("确保数据格式兼容性...")
        if self.use_cupy:
            print("将GPU数据转换回NumPy数组...")
            self.X_train_scaled = self._to_cpu(self.X_train_scaled)
            self.X_test_scaled = self._to_cpu(self.X_test_scaled)
            print("✓ 数据已转换回NumPy数组")

        print(f"\n训练集大小: {self.X_train_scaled.shape}")
        print(f"测试集大小: {self.X_test_scaled.shape}")

        return self.X_train_scaled, self.X_test_scaled, self.y_train_balanced, self.y_test

    def get_gpu_params(self):
        """获取GPU参数"""
        if self.has_gpu:
            return {
                'xgb': {'tree_method': ['gpu_hist'], 'gpu_id': [0]},
                'lgb': {'device': ['gpu'], 'gpu_platform_id': [0], 'gpu_device_id': [0]}
            }
        else:
            return {
                'xgb': {'tree_method': ['hist']},
                'lgb': {'device': ['cpu']}
            }


    def train_xgboost_optimized(self):
        """训练 XGBoost 模型（带优化参数 + 早停机制）"""
        print("\n=== 训练 XGBoost 模型（优化参数 + 早停机制） ===")

        # 初始化训练进度
        self._init_progress(100, "XGBoost模型训练")

        try:
            from xgboost import XGBClassifier

            # 使用RandomizedSearchCV替代GridSearchCV大幅提升速度
            if self.test_mode:
                # 测试模式：使用RandomizedSearchCV快速搜索
                param_dist = {
                    "n_estimators": [50, 100, 200],
                    "max_depth": [4, 6, 8],
                    "learning_rate": [0.05, 0.1, 0.2],
                    "subsample": [0.8, 0.9, 1.0],
                    "colsample_bytree": [0.8, 0.9, 1.0],
                    "gamma": [0, 0.1, 0.2],
                    "min_child_weight": [1, 3, 5],
                    "reg_alpha": [0, 0.1, 0.3],
                    "reg_lambda": [1, 1.5, 2]
                }
                print("测试模式：使用RandomizedSearchCV快速搜索")
            elif self.fast_mode:
                # 快速模式：使用RandomizedSearchCV平衡搜索
                param_dist = {
                    "n_estimators": [100, 200, 300],
                    "max_depth": [6, 8, 10],
                    "learning_rate": [0.03, 0.05, 0.1],
                    "subsample": [0.7, 0.8, 0.9],
                    "colsample_bytree": [0.7, 0.8, 0.9],
                    "gamma": [0, 0.1, 0.2, 0.3],
                    "min_child_weight": [1, 3, 5, 7],
                    "reg_alpha": [0, 0.1, 0.3, 0.5],
                    "reg_lambda": [1, 1.5, 2, 3]
                }
                print("快速模式：使用RandomizedSearchCV平衡搜索")
            else:
                # 正常模式：使用RandomizedSearchCV全面搜索
                param_dist = {
                    "n_estimators": [200, 300, 500, 800],
                    "max_depth": [6, 8, 10, 12],
                    "learning_rate": [0.01, 0.03, 0.05, 0.1],
                    "subsample": [0.6, 0.7, 0.8, 0.9],
                    "colsample_bytree": [0.6, 0.7, 0.8, 0.9],
                    "gamma": [0, 0.1, 0.2, 0.3, 0.5],
                    "min_child_weight": [1, 3, 5, 7, 10],
                    "reg_alpha": [0, 0.1, 0.3, 0.5, 1.0],
                    "reg_lambda": [1, 1.5, 2, 3, 5]
                }
                print("正常模式：使用RandomizedSearchCV全面搜索")

            # 根据GPU可用性选择最佳配置
            if self.has_gpu:
                # 检查GPU内存是否足够
                try:
                    import cupy as cp
                    gpu_memory = cp.cuda.Device().mem_info[1] / 1024**3  # GB
                    if gpu_memory < 2.0:  # 如果GPU内存小于2GB，使用CPU
                        print("⚠️ GPU内存不足，切换到CPU模式")
                        tree_method = "hist"
                        gpu_id = None
                        n_jobs = -1
                    else:
                        tree_method = "gpu_hist"
                        gpu_id = 0
                        n_jobs = 1  # GPU模式下禁用CPU并行
                        print("🚀 使用XGBoost GPU加速训练")
                        print(f"   - tree_method: {tree_method}")
                        print(f"   - gpu_id: {gpu_id}")
                        print(f"   - GPU内存: {gpu_memory:.1f}GB")
                except ImportError:
                    print("⚠️ CuPy未安装，无法使用GPU，切换到CPU模式")
                    tree_method = "hist"
                    gpu_id = None
                    n_jobs = -1
                except Exception as e:
                    print(f"⚠️ GPU检测失败: {e}，切换到CPU模式")
                    tree_method = "hist"
                    gpu_id = None
                    n_jobs = -1
            else:
                tree_method = "hist"
                gpu_id = None
                n_jobs = -1  # CPU模式下启用并行
                print("使用XGBoost CPU模式")
            
            # 获取唯一标签数量
            unique_classes = len(np.unique(self.y_train_balanced))
            print(f"XGBoost类别数量: {unique_classes}")
            
            xgb_model = XGBClassifier(
                objective="multi:softmax",
                num_class=unique_classes,
                eval_metric="mlogloss",
                use_label_encoder=False,
                tree_method=tree_method,
                gpu_id=gpu_id,
                random_state=42,
                n_jobs=n_jobs,
                verbosity=0  # 减少输出
            )

            # 根据模式调整交叉验证 - 使用分层K折
            if self.test_mode:
                cv_folds = 2  # 测试模式使用最少折数
            elif self.fast_mode:
                cv_folds = 3  # 快速模式使用较少折数
            else:
                cv_folds = 5  # 正常模式使用更多折数
            cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
            
            # 使用RandomizedSearchCV大幅提升速度
            
            # 根据模式调整搜索次数
            if self.test_mode:
                n_iter = 10  # 测试模式：10次随机搜索
            elif self.fast_mode:
                n_iter = 20  # 快速模式：20次随机搜索
            else:
                n_iter = 50  # 正常模式：50次随机搜索
            
            random_search = RandomizedSearchCV(
                estimator=xgb_model,
                param_distributions=param_dist,
                n_iter=n_iter,  # 随机搜索次数
                cv=cv,  # 使用分层K折交叉验证
                n_jobs=-1,  # 启用所有CPU核心并行
                scoring="f1_weighted",
                verbose=1,  # 显示进度
                random_state=42,  # 确保可重复性
                error_score='raise'  # 显示详细错误信息
            )

            # 使用RandomizedSearchCV进行训练
            print(f"开始XGBoost随机搜索训练（{n_iter}次搜索）...")
            
            # 使用RandomizedSearchCV进行训练
            random_search.fit(self.X_train_scaled, self.y_train_balanced)
            
            # 更新进度到80%
            self._update_progress(80, extra_info="参数搜索完成")

            # 保存最佳模型
            self.models["xgb"] = random_search.best_estimator_
            print("最佳参数:", random_search.best_params_)
            print("最佳交叉验证得分:", random_search.best_score_)

            # 更新进度到90%
            self._update_progress(90, extra_info="模型训练完成")
            
            # 测试集预测
            y_pred = self.models["xgb"].predict(self.X_test_scaled)
            
            # 保存结果
            self.results['xgb'] = {
                'accuracy': accuracy_score(self.y_test, y_pred),
                'f1': f1_score(self.y_test, y_pred, average='weighted'),
                'predictions': y_pred
            }

            print("XGBoost 准确率:", self.results['xgb']['accuracy'])
            print("XGBoost F1 分数:", self.results['xgb']['f1'])
            
            # 完成训练进度
            self._finish_progress(success=True)
            
            # 过拟合检测
            train_test_gap = random_search.best_score_ - self.results['xgb']['f1']
            print(f"训练-测试F1差距: {train_test_gap:.4f}")
            if train_test_gap > 0.2:
                print("⚠️ 检测到过拟合！建议:")
                print("  1. 增加正则化参数")
                print("  2. 减少模型复杂度")
                print("  3. 增加训练数据")
            elif train_test_gap > 0.1:
                print("⚠️ 轻微过拟合，建议增加正则化")
            else:
                print("✓ 模型泛化能力良好")

        except Exception as e:
            print("训练过程中出现错误:", str(e))
            
            # 清理GPU内存
            if self.has_gpu:
                self._clear_gpu_memory()
            
            print("尝试使用简单参数训练XGBoost...")
            try:
                # 备用简单训练 - 使用更保守的参数
                xgb_simple = XGBClassifier(
                    n_estimators=50,  # 减少树的数量
                    max_depth=4,      # 减少深度
                    learning_rate=0.1, 
                    random_state=42, 
                    eval_metric='mlogloss',
                    tree_method='hist',  # 强制使用CPU
                    n_jobs=1           # 单线程避免内存问题
                )
                xgb_simple.fit(self.X_train_scaled, self.y_train_balanced)
                self.models['xgb'] = xgb_simple
                
                y_pred = xgb_simple.predict(self.X_test_scaled)
                self.results['xgb'] = {
                    'accuracy': accuracy_score(self.y_test, y_pred),
                    'f1': f1_score(self.y_test, y_pred, average='weighted'),
                    'predictions': y_pred
                }
                
                print(f"简单XGBoost准确率: {self.results['xgb']['accuracy']:.4f}")
                print(f"简单XGBoost F1分数: {self.results['xgb']['f1']:.4f}")
                
                # 完成训练进度
                self._finish_progress(success=True)
                
            except Exception as e2:
                print(f"XGBoost备用训练也失败: {e2}")
                self._finish_progress(success=False)



    def predict(self, new_data, model_name='xgb'):
        """
        使用指定模型进行预测
        :param new_data: pd.DataFrame 或 np.array
        :param model_name: 'rf' / 'xgb' / 'lgb'
        """
        if model_name not in self.models:
            raise ValueError(f"模型 {model_name} 尚未训练！")

        model = self.models[model_name]

        if isinstance(new_data, pd.DataFrame):
            X_new = new_data.values
        else:
            X_new = np.array(new_data)

        if model_name == 'lgb':  # LightGBM 特殊处理
            y_pred = model.predict(X_new, num_iteration=model.best_iteration)
            return np.argmax(y_pred, axis=1)
        else:
            return model.predict(X_new)



    def compare_models(self):
        """分析XGBoost模型性能"""
        print("\n" + "=" * 60)
        print("步骤4: XGBoost模型性能分析")
        print("=" * 60)
        
        if 'xgb' not in self.results:
            print("⚠️ 没有可用的XGBoost模型结果")
            return None
        
        results = self.results['xgb']
        print(f"\n📊 XGBoost模型性能:")
        print(f"   准确率: {results['accuracy']:.4f}")
        print(f"   F1分数: {results['f1']:.4f}")
        
        # 性能等级评估
        f1_score_val = results['f1']
        if f1_score_val >= 0.9:
            level = "优秀"
            emoji = "🟢"
        elif f1_score_val >= 0.8:
            level = "良好"
            emoji = "🟡"
        elif f1_score_val >= 0.7:
            level = "一般"
            emoji = "🟠"
        else:
            level = "需要改进"
            emoji = "🔴"
        
        print(f"{emoji} 性能等级: {level}")
        
        return results

    def detailed_evaluation(self, model_name='xgb'):
        """详细评估最佳模型"""
        print(f"\n" + "=" * 60)
        print(f"步骤5: {model_name.upper()}模型详细评估")
        print("=" * 60)

        if model_name not in self.results:
            print(f"模型 {model_name} 不存在于结果中")
            return None
            
        y_pred = self.results[model_name]['predictions']

        # 分类报告
        print("详细分类报告:")
        target_names = ['无受伤', '轻伤', '重伤/死亡']
        
        # 确保标签格式一致
        if hasattr(self, 'label_mapping') and self.label_mapping:
            # 如果使用了标签映射，需要将测试标签也转换
            reverse_mapping = {v: k for k, v in self.label_mapping.items()}
            y_test_for_eval = np.array([reverse_mapping.get(test, test) for test in self.y_test])
            y_pred_for_eval = y_pred  # 预测结果已经是原始格式
        else:
            y_test_for_eval = self.y_test
            y_pred_for_eval = y_pred
        
        # 修复标签数量不匹配问题
        unique_test = np.unique(y_test_for_eval)
        unique_pred = np.unique(y_pred_for_eval)
        print(f"测试标签: {unique_test}")
        print(f"预测标签: {unique_pred}")
        
        # 确保标签范围一致
        if len(unique_test) != len(unique_pred) or not np.array_equal(unique_test, unique_pred):
            print("⚠️ 标签不匹配，使用数字标签")
            print(classification_report(y_test_for_eval, y_pred_for_eval))
            # 更新target_names以匹配实际标签
            target_names = [f"类别{i}" for i in sorted(unique_test)]
        else:
            print(classification_report(y_test_for_eval, y_pred_for_eval, target_names=target_names))

        # 混淆矩阵
        cm = confusion_matrix(y_test_for_eval, y_pred_for_eval)
        print("\n混淆矩阵:")
        print("     预测")
        
        # 动态生成列标题
        unique_labels = sorted(np.unique(np.concatenate([y_test_for_eval, y_pred_for_eval])))
        col_headers = " ".join([f"{label:>6}" for label in unique_labels])
        print(f"实际 {col_headers}")
        
        for i, row in enumerate(cm):
            if i < len(target_names):
                risk_name = target_names[i]
            else:
                risk_name = f"类别{i}"
            row_str = " ".join([f"{val:>6}" for val in row])
            print(f"{risk_name:<8} {row_str}")

        # 计算各类别的精确率、召回率、F1分数
        precision = precision_score(y_test_for_eval, y_pred_for_eval, average=None)
        recall = recall_score(y_test_for_eval, y_pred_for_eval, average=None)
        f1 = f1_score(y_test_for_eval, y_pred_for_eval, average=None)

        print("\n各类别详细指标:")
        for i, (p, r, f) in enumerate(zip(precision, recall, f1)):
            if i < len(target_names):
                category_name = target_names[i]
            else:
                category_name = f"类别{i}"
            print(f"{category_name}: 精确率={p:.3f}, 召回率={r:.3f}, F1={f:.3f}")

        # 可视化混淆矩阵
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=target_names,
                    yticklabels=target_names)
        plt.title(f'{model_name.upper()}模型混淆矩阵')
        plt.xlabel('预测值')
        plt.ylabel('实际值')
        plt.tight_layout()
        plt.savefig(f'{model_name}_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()

        return cm

    def model_performance_diagnosis(self):
        """模型性能诊断和优化建议"""
        print("🔍 进行模型性能诊断...")
        
        if not self.results:
            print("⚠️ 没有可用的模型结果进行诊断")
            return
        
        # 1. 基础性能分析
        print("\n📊 基础性能分析:")
        best_model_name = max(self.results.keys(), key=lambda x: self.results[x]['f1'])
        best_f1 = self.results[best_model_name]['f1']
        best_acc = self.results[best_model_name]['accuracy']
        
        print(f"最佳模型: {best_model_name.upper()}")
        print(f"最佳F1分数: {best_f1:.4f}")
        print(f"最佳准确率: {best_acc:.4f}")
        
        # 2. 性能等级评估
        if best_f1 >= 0.9:
            performance_level = "优秀"
            color = "🟢"
        elif best_f1 >= 0.8:
            performance_level = "良好"
            color = "🟡"
        elif best_f1 >= 0.7:
            performance_level = "一般"
            color = "🟠"
        else:
            performance_level = "需要改进"
            color = "🔴"
        
        print(f"{color} 性能等级: {performance_level}")
        
        # 3. 模型一致性分析
        print("\n🔄 模型一致性分析:")
        f1_scores = [self.results[model]['f1'] for model in self.results.keys()]
        f1_std = np.std(f1_scores)
        f1_mean = np.mean(f1_scores)
        
        print(f"F1分数标准差: {f1_std:.4f}")
        print(f"F1分数平均值: {f1_mean:.4f}")
        
        if f1_std < 0.05:
            consistency = "高一致性"
            print(f"✅ {consistency} - 模型表现稳定")
        elif f1_std < 0.1:
            consistency = "中等一致性"
            print(f"⚠️ {consistency} - 模型表现有一定波动")
        else:
            consistency = "低一致性"
            print(f"❌ {consistency} - 模型表现不稳定")
        
        # 4. 过拟合检测
        print("\n🎯 过拟合检测:")
        if hasattr(self, 'best_score') and self.best_score > 0:
            train_test_gap = self.best_score - best_f1
            print(f"训练-测试F1差距: {train_test_gap:.4f}")
            
            if train_test_gap > 0.2:
                print("❌ 严重过拟合！建议:")
                print("  1. 增加正则化参数 (reg_alpha, reg_lambda)")
                print("  2. 减少模型复杂度 (max_depth, n_estimators)")
                print("  3. 增加训练数据量")
                print("  4. 使用更强的早停机制")
                print("  5. 尝试集成学习")
            elif train_test_gap > 0.1:
                print("⚠️ 轻微过拟合，建议:")
                print("  1. 适度增加正则化")
                print("  2. 减少模型复杂度")
                print("  3. 使用早停机制")
            else:
                print("✅ 模型泛化能力良好")
        
        # 5. 类别平衡分析
        print("\n⚖️ 类别平衡分析:")
        if hasattr(self, 'y_train_balanced'):
            class_dist = pd.Series(self.y_train_balanced).value_counts().sort_index()
            min_class = class_dist.min()
            max_class = class_dist.max()
            imbalance_ratio = max_class / min_class
            
            print(f"类别不平衡比例: {imbalance_ratio:.2f}")
            if imbalance_ratio > 10:
                print("❌ 严重类别不平衡！建议:")
                print("  1. 使用SMOTE等过采样技术")
                print("  2. 调整class_weight参数")
                print("  3. 使用F1分数作为评估指标")
            elif imbalance_ratio > 3:
                print("⚠️ 中等类别不平衡，建议:")
                print("  1. 适度使用过采样")
                print("  2. 调整class_weight参数")
            else:
                print("✅ 类别分布相对平衡")
        
        # 6. 特征质量分析
        print("\n🔧 特征质量分析:")
        if hasattr(self, 'feature_names'):
            print(f"特征数量: {len(self.feature_names)}")
            
            # 检查特征多样性
            if len(self.feature_names) < 10:
                print("⚠️ 特征数量较少，建议:")
                print("  1. 增加特征工程")
                print("  2. 创建更多交互特征")
                print("  3. 使用多项式特征")
            elif len(self.feature_names) > 100:
                print("⚠️ 特征数量较多，建议:")
                print("  1. 进行特征选择")
                print("  2. 使用降维技术")
                print("  3. 增加正则化")
            else:
                print("✅ 特征数量适中")
        
        # 7. 优化建议
        print("\n💡 优化建议:")
        
        if best_f1 < 0.8:
            print("🎯 提升准确率建议:")
            print("  1. 增加更多有意义的特征")
            print("  2. 尝试不同的模型算法")
            print("  3. 使用集成学习方法")
            print("  4. 调整超参数")
            print("  5. 增加训练数据量")
        
        if f1_std > 0.1:
            print("🎯 提升稳定性建议:")
            print("  1. 使用交叉验证")
            print("  2. 增加正则化")
            print("  3. 使用集成学习")
            print("  4. 检查数据质量")
        
        if hasattr(self, 'best_score') and self.best_score - best_f1 > 0.1:
            print("🎯 减少过拟合建议:")
            print("  1. 增加正则化参数")
            print("  2. 减少模型复杂度")
            print("  3. 使用早停机制")
            print("  4. 增加训练数据")
        
        print("\n" + "="*50)
        print("诊断完成！请根据建议进行模型优化。")
        print("="*50)

    def feature_importance_analysis(self):
        """特征重要性分析"""
        print("\n" + "=" * 60)
        print("步骤7: 特征重要性分析")
        print("=" * 60)

        # 获取XGBoost的特征重要性
        if 'xgb' in self.models:
            importance = self.models['xgb'].feature_importances_
            feature_importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': importance
            }).sort_values('importance', ascending=False)

            print("Top 20 重要特征:")
            for i, row in feature_importance.head(20).iterrows():
                print(f"{row['feature']:30s}: {row['importance']:.4f}")

            # 可视化特征重要性
            plt.figure(figsize=(12, 10))
            top_features = feature_importance.head(20)
            sns.barplot(data=top_features, x='importance', y='feature')
            plt.title('XGBoost特征重要性排序 (Top 20)')
            plt.xlabel('重要性')
            plt.tight_layout()
            plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
            plt.show()

            return feature_importance
        else:
            print("⚠️ 没有可用的XGBoost模型进行特征重要性分析")
            return None

    def shap_analysis(self, model_name='xgb', sample_size=1000):
        """SHAP可解释性分析"""
        print("\n" + "=" * 60)
        print("步骤8: SHAP可解释性分析")
        print("=" * 60)
        
        if not SHAP_AVAILABLE:
            print("SHAP 未安装，跳过SHAP分析")
            return None, None
        
        try:
            if model_name not in self.models:
                print(f"模型 {model_name} 不存在")
                return None, None
            
            model = self.models[model_name]
            
            # 采样数据以加快计算
            if len(self.X_test_scaled) > sample_size:
                sample_indices = np.random.choice(len(self.X_test_scaled), sample_size, replace=False)
                X_sample = self.X_test_scaled[sample_indices]
            else:
                X_sample = self.X_test_scaled
            
            print(f"使用 {len(X_sample)} 个样本进行SHAP分析...")
            
            # 创建SHAP解释器
            try:
                if hasattr(model, 'predict_proba'):
                    # 对于支持概率预测的模型
                    explainer = shap.TreeExplainer(model)
                    shap_values = explainer.shap_values(X_sample)
                else:
                    # 对于其他模型，使用KernelExplainer
                    def model_predict(X):
                        return model.predict(X)
                    explainer = shap.KernelExplainer(model_predict, X_sample[:100])
                    shap_values = explainer.shap_values(X_sample[:100])
            except Exception as e:
                print(f"SHAP解释器创建失败: {e}")
                return None, None
            
            # 1. 特征重要性图
            try:
                plt.figure(figsize=(10, 8))
                if isinstance(shap_values, list):
                    # 多分类情况，取第一个类别
                    shap.summary_plot(shap_values[0], X_sample, feature_names=self.feature_names, show=False)
                else:
                    shap.summary_plot(shap_values, X_sample, feature_names=self.feature_names, show=False)
                plt.title(f'{model_name.upper()} SHAP特征重要性')
                plt.tight_layout()
                plt.savefig(f'{model_name}_shap_summary.png', dpi=300, bbox_inches='tight')
                plt.show()
            except Exception as e:
                print(f"SHAP特征重要性图生成失败: {e}")
                # 使用简单的条形图替代
                try:
                    plt.figure(figsize=(10, 8))
                    if isinstance(shap_values, list):
                        shap.bar_plot(shap_values[0], show=False)
                    else:
                        shap.bar_plot(shap_values, show=False)
                    plt.title(f'{model_name.upper()} SHAP特征重要性')
                    plt.tight_layout()
                    plt.savefig(f'{model_name}_shap_summary.png', dpi=300, bbox_inches='tight')
                    plt.show()
                except Exception as e2:
                    print(f"SHAP条形图也生成失败: {e2}")
            
            # 2. 特征交互分析
            try:
                if isinstance(shap_values, list):
                    shap_interaction = explainer.shap_interaction_values(X_sample[:100])
                    plt.figure(figsize=(12, 10))
                    shap.summary_plot(shap_interaction[0], X_sample[:100], feature_names=self.feature_names, show=False)
                    plt.title(f'{model_name.upper()} SHAP特征交互')
                    plt.tight_layout()
                    plt.savefig(f'{model_name}_shap_interaction.png', dpi=300, bbox_inches='tight')
                    plt.show()
            except Exception as e:
                print(f"SHAP特征交互分析失败: {e}")
            
            # 3. 单个预测解释（瀑布图）- 修复参数错误
            if len(X_sample) > 0:
                try:
                    plt.figure(figsize=(10, 6))
                    if isinstance(shap_values, list):
                        # 对于多分类，使用正确的参数格式
                        shap.waterfall_plot(explainer.expected_value[0], shap_values[0][0], show=False)
                    else:
                        # 对于二分类，使用正确的参数格式
                        shap.waterfall_plot(explainer.expected_value, shap_values[0], show=False)
                    plt.title(f'{model_name.upper()} 单个预测解释')
                    plt.tight_layout()
                    plt.savefig(f'{model_name}_shap_waterfall.png', dpi=300, bbox_inches='tight')
                    plt.show()
                except Exception as e:
                    print(f"瀑布图生成失败，使用替代方案: {e}")
                    # 使用替代的可视化方法
                    try:
                        plt.figure(figsize=(10, 6))
                        if isinstance(shap_values, list):
                            shap.bar_plot(shap_values[0][0], show=False)
                        else:
                            shap.bar_plot(shap_values[0], show=False)
                        plt.title(f'{model_name.upper()} 特征贡献度')
                        plt.tight_layout()
                        plt.savefig(f'{model_name}_shap_bar.png', dpi=300, bbox_inches='tight')
                        plt.show()
                    except Exception as e2:
                        print(f"替代可视化也失败: {e2}")
            
            print("SHAP分析完成！")
            return explainer, shap_values
            
        except Exception as e:
            print(f"SHAP分析出错: {e}")
            return None, None

    def ale_analysis(self, model_name='xgb', features=None):
        """ALE (Accumulated Local Effects) 分析"""
        print("\n" + "=" * 60)
        print("步骤9: ALE可解释性分析")
        print("=" * 60)
        
        if not ALE_AVAILABLE:
            print("Alibi 未安装或导入失败，跳过ALE分析")
            print("建议手动安装: pip install --upgrade numpy alibi")
            return None
        
        try:
            if model_name not in self.models:
                print(f"模型 {model_name} 不存在")
                return None
            
            model = self.models[model_name]
            
            # 选择要分析的特征
            if features is None:
                # 选择前5个最重要的特征
                if 'rf' in self.models:
                    importance = self.models['rf'].feature_importances_
                    top_indices = np.argsort(importance)[-5:]
                    features = [self.feature_names[i] for i in top_indices]
                else:
                    features = self.feature_names[:5]
            
            print(f"分析特征: {features}")
            
            # 创建ALE解释器
            ale_explainer = ALE(model.predict_proba, feature_names=self.feature_names)
            
            # 计算ALE值
            ale_result = ale_explainer.explain(self.X_test_scaled[:1000])
            
            # 可视化ALE图
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            axes = axes.flatten()
            
            for i, feature in enumerate(features):
                if i < len(axes):
                    feature_idx = self.feature_names.index(feature)
                    
                    # 绘制ALE图
                    axes[i].plot(ale_result.data['ale_values'][feature_idx], 
                               ale_result.data['ale_values'][feature_idx])
                    axes[i].set_title(f'ALE - {feature}')
                    axes[i].set_xlabel(feature)
                    axes[i].set_ylabel('ALE值')
                    axes[i].grid(True, alpha=0.3)
            
            # 隐藏多余的子图
            for i in range(len(features), len(axes)):
                axes[i].set_visible(False)
            
            plt.tight_layout()
            plt.savefig(f'{model_name}_ale_analysis.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            print("ALE分析完成！")
            return ale_result
            
        except Exception as e:
            print(f"ALE分析出错: {e}")
            print("这可能是由于numpy版本兼容性问题导致的")
            return None




    def save_models(self):
        """保存所有模型"""
        print("\n" + "=" * 60)
        print("步骤10: 保存模型")
        print("=" * 60)

        # 保存所有模型
        for name, model in self.models.items():
            filename = f'colab_{name}_model.pkl'
            joblib.dump(model, filename)
            print(f"已保存 {name} 模型: {filename}")

        # 保存预处理器
        joblib.dump(self.scaler, 'colab_scaler.pkl')
        print("已保存标准化器: colab_scaler.pkl")

        # 保存模型信息
        model_info = {
            'feature_names': self.feature_names,
            'target_classes': sorted(self.y.unique()),
            'model_results': self.results,
            'best_model': 'stacking',
            'data_utilization': len(self.df) / 528822 if len(self.df) > 0 else 0,
            'is_colab': self.is_colab,
            'has_gpu': self.has_gpu
        }
        joblib.dump(model_info, 'colab_model_info.pkl')
        print("已保存模型信息: colab_model_info.pkl")

        # 在Colab中提供下载链接
        if self.is_colab:
            print("\n在Google Colab中，你可以下载模型文件:")
            from google.colab import files
            import zipfile

            model_files = [f'colab_{name}_model.pkl' for name in self.models]
            with zipfile.ZipFile('colab_models.zip', 'w') as zipf:
                for file in model_files:
                    if os.path.exists(file):
                        zipf.write(file)
            files.download('colab_models.zip')
            files.download('colab_scaler.pkl')
            files.download('colab_model_info.pkl')


def main(fast_mode=False, skip_install=False, data_path=None, test_mode=False):
    """主函数"""
    print("道路风险预测模型 - 本地/Colab优化版本")
    print("支持本地环境和Google Colab环境，包含自动检测和适配功能")
    if test_mode:
        print("🧪 测试模式已启用")
    elif fast_mode:
        print("🚀 快速模式已启用")
    if skip_install:
        print("⏭️ 跳过依赖安装")
    if data_path:
        print(f"📁 使用指定数据文件: {data_path}")
    print("=" * 80)

    # 初始化预测器
    predictor = ColabRoadRiskPredictor(fast_mode=fast_mode, test_mode=test_mode, data_path=data_path)

    try:
        # 初始化总体进度跟踪
        predictor._init_overall_progress()
        
        # 检查GPU要求
        predictor._check_gpu_requirements()
        
        # 0. 安装依赖
        predictor.install_dependencies(skip_install=skip_install)

        # 1. 数据加载和预处理
        predictor.load_and_preprocess_data()
        predictor._show_overall_progress("数据加载完成")

        # 2. 高级特征工程
        predictor.advanced_feature_engineering()
        predictor._optimize_memory_usage()  # 优化内存使用
        predictor._show_overall_progress("特征工程完成")

        # 3. 处理类别不平衡
        predictor.handle_class_imbalance()
        predictor._optimize_memory_usage()  # 优化内存使用
        predictor._show_overall_progress("类别平衡完成")

        # 4. 训练XGBoost模型（专注优化）
        print("🚀 训练XGBoost模型（专注优化）...")
        predictor.train_xgboost_optimized()
        predictor._show_overall_progress("模型训练完成")

        # 5. 比较模型性能
        predictor.compare_models()

        # 6. 模型性能诊断和优化建议
        print("\n" + "=" * 60)
        print("步骤6: XGBoost模型性能诊断")
        print("=" * 60)
        
        # 性能诊断
        predictor.model_performance_diagnosis()
        
        # 详细评估
        predictor.detailed_evaluation('xgb')

        # 7. 特征重要性分析
        predictor.feature_importance_analysis()
        
        # 8. 可解释性分析
        print("\n" + "=" * 60)
        print("步骤11: 模型可解释性分析")
        print("=" * 60)
        
        if SHAP_AVAILABLE:
            print("🔍 进行SHAP分析...")
            predictor.shap_analysis('xgb')
        else:
            print("⚠️ SHAP未安装，跳过SHAP分析")
            
        if ALE_AVAILABLE:
            print("🔍 进行ALE分析...")
            predictor.ale_analysis('xgb')
        else:
            print("⚠️ ALE未安装，跳过ALE分析")
        

        # 9. 保存模型
        predictor.save_models()

        print("\n" + "=" * 80)
        print("Colab模型训练完成！")
        print(f"环境: {'Google Colab' if predictor.is_colab else '本地'}")
        print(f"GPU: {'可用' if predictor.has_gpu else '不可用'}")
        print(f"数据利用率: {len(predictor.df)/528822*100:.1f}%")

        # 显示最佳模型性能
        best_model = 'stacking'
        if best_model in predictor.results:
            print(f"最佳模型 ({best_model.upper()}) 准确率: {predictor.results[best_model]['accuracy']:.4f}")
            print(f"最佳模型 ({best_model.upper()}) F1分数: {predictor.results[best_model]['f1']:.4f}")

        print("=" * 80)

    except Exception as e:
        print(f"训练过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

def run_fast_mode():
    """运行快速模式"""
    print("启动快速模式...")
    main(fast_mode=True)

def run_skip_install():
    """运行跳过安装模式"""
    print("启动跳过安装模式...")
    main(skip_install=True)

def run_fast_skip_install():
    """运行快速模式并跳过安装"""
    print("启动快速模式（跳过安装）...")
    main(fast_mode=True, skip_install=True)

def run_with_data_path(data_path):
    """使用指定数据文件运行"""
    print(f"使用数据文件: {data_path}")
    main(data_path=data_path)

def run_fast_with_data_path(data_path):
    """使用指定数据文件运行快速模式"""
    print(f"使用数据文件运行快速模式: {data_path}")
    main(fast_mode=True, data_path=data_path)

def run_test_mode():
    """运行测试模式"""
    print("启动测试模式...")
    main(test_mode=True)

def run_ultra_fast_mode():
    """运行超快速模式"""
    print("启动超快速模式...")
    main(fast_mode=True, test_mode=True)  # 同时启用快速和测试模式

def run_test_with_data_path(data_path):
    """使用指定数据文件运行测试模式"""
    print(f"使用数据文件运行测试模式: {data_path}")
    main(test_mode=True, data_path=data_path)

def test_gpu_performance():
    """测试GPU性能"""
    print("🧪 测试GPU性能...")
    
    try:
        import cupy as cp
        
        # 创建测试数据
        size = 10000
        print(f"创建 {size}x{size} 矩阵进行测试...")
        
        # CPU测试
        start_time = time.time()
        cpu_data = np.random.rand(size, size)
        cpu_result = np.dot(cpu_data, cpu_data.T)
        cpu_time = time.time() - start_time
        print(f"CPU计算时间: {cpu_time:.3f}秒")
        
        # GPU测试
        start_time = time.time()
        gpu_data = cp.asarray(cpu_data)
        gpu_result = cp.dot(gpu_data, gpu_data.T)
        cp.cuda.Stream.null.synchronize()  # 等待GPU完成
        gpu_time = time.time() - start_time
        print(f"GPU计算时间: {gpu_time:.3f}秒")
        
        # 计算加速比
        speedup = cpu_time / gpu_time
        print(f"🚀 GPU加速比: {speedup:.2f}x")
        
        # 清理GPU内存
        del gpu_data, gpu_result
        cp.get_default_memory_pool().free_all_blocks()
        
        return speedup
        
    except ImportError:
        print("❌ CuPy未安装，无法进行GPU性能测试")
        return 0
    except Exception as e:
        print(f"❌ GPU性能测试失败: {e}")
        return 0

def run_system_detection():
    """运行系统环境检测"""
    print("🔍 启动系统环境检测...")
    predictor = ColabRoadRiskPredictor()
    gpu_available = predictor.system_detection()
    
    if gpu_available:
        print("\n✅ 检测结果：系统支持GPU加速")
        print("💡 建议：使用GPU模式可以获得更好的训练性能")
    else:
        print("\n⚠️ 检测结果：系统不支持GPU加速")
        print("💡 建议：将使用CPU模式，性能仍然很好")
    
    return gpu_available

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        if sys.argv[1] == "--fast":
            run_fast_mode()
        elif sys.argv[1] == "--skip-install":
            run_skip_install()
        elif sys.argv[1] == "--fast-skip":
            run_fast_skip_install()
        elif sys.argv[1] == "--test":
            run_test_mode()
        elif sys.argv[1] == "--ultra-fast":
            run_ultra_fast_mode()
        elif sys.argv[1] == "--test-gpu":
            test_gpu_performance()
        elif sys.argv[1] == "--detect":
            run_system_detection()
        elif sys.argv[1] == "--data-path" and len(sys.argv) > 2:
            run_with_data_path(sys.argv[2])
        elif sys.argv[1] == "--fast-data" and len(sys.argv) > 2:
            run_fast_with_data_path(sys.argv[2])
        elif sys.argv[1] == "--test-data" and len(sys.argv) > 2:
            run_test_with_data_path(sys.argv[2])
        elif sys.argv[1] == "--help":
            print("使用方法:")
            print("  python update.py                           # 正常模式")
            print("  python update.py --fast                    # 快速模式")
            print("  python update.py --test                    # 测试模式（最小数据集）")
            print("  python update.py --ultra-fast              # 超快速模式（最快）")
            print("  python update.py --skip-install            # 跳过安装模式")
            print("  python update.py --fast-skip               # 快速模式+跳过安装")
            print("  python update.py --data-path <文件路径>     # 指定数据文件")
            print("  python update.py --fast-data <文件路径>     # 快速模式+指定文件")
            print("  python update.py --test-data <文件路径>     # 测试模式+指定文件")
            print("  python update.py --test-gpu                # GPU性能测试")
            print("  python update.py --detect                  # 系统环境检测")
            print("  python update.py --help                    # 显示帮助")
            print("\n本地环境推荐使用:")
            print("  python update.py --ultra-fast              # 超快速模式（推荐）")
            print("  python update.py --test                    # 测试模式")
            print("  python update.py --fast-skip               # 快速启动")
            print("  python update.py --test-data data.csv      # 指定文件测试模式")
            print("\n数据文件放置位置:")
            print("  - 当前目录: resolution.csv")
            print("  - data/目录: data/resolution.csv")
            print("  - datasets/目录: datasets/resolution.csv")
            print("  - 任意位置: --data-path /path/to/file.csv")
        else:
            print(f"未知参数: {sys.argv[1]}")
            print("使用 --help 查看帮助信息")
    else:
        main()
