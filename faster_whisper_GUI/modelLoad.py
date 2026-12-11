# coding:utf-8

from typing import (List, Optional, TypedDict, Union)
from PySide6.QtCore import QThread, Signal
from faster_whisper import WhisperModel

from .cohere_transcribe.model_ids import is_cohere_model


class modelParamDict(TypedDict):
    model_size_or_path: str
    device: str
    device_index: Union[int, List[int]]
    compute_type: str
    cpu_threads: int
    num_workers: int
    download_root: Optional[str]
    local_files_only: bool

class LoadModelWorker(QThread):
    setStatusSignal = Signal(bool)
    loadModelOverSignal = Signal(bool)

    def __init__(self, modelParam: modelParamDict, use_v3_model:bool = False , parent = None):
        super().__init__(parent=parent)
        self.isRunning = False
        self.model_size_or_path: str = modelParam["model_size_or_path"]
        self.device: str = modelParam["device"]
        self.device_index: Union[int, List[int]] = modelParam["device_index"]
        self.compute_type: str = modelParam["compute_type"]
        self.cpu_threads: int = modelParam["cpu_threads"]
        self.num_workers: int = modelParam["num_workers"]
        self.download_root: Optional[str] = modelParam["download_root"]
        self.local_files_only: bool = modelParam["local_files_only"]
        self.use_v3_model :bool = use_v3_model

        self.model = None

    def run(self) -> None:
        self.isRunning = True
        try:
            if is_cohere_model(self.model_size_or_path):
                self.model = self.loadCohereModel()
            else:
                self.model = self.loadWhisperModel()
        except Exception:
            self.model = None
            self.setStatusSignal.emit(False)
            raise
        finally:
            self.isRunning = False

        print("\nLoad over")
        print(self.model_size_or_path)
        # Emitted only once self.model is set: the slot reads it.
        self.setStatusSignal.emit(True)

    def stop(self):
        self.isRunning = False

    def loadCohereModel(self):
        # Imported here so Whisper-only users never pay for loading transformers.
        from .cohere_transcribe.model import CohereLoadOptions, CohereTranscribeModel

        print("\n[Using Cohere Transcribe backend]")
        device_index = self.device_index[0] if isinstance(self.device_index, list) else self.device_index
        return CohereTranscribeModel(CohereLoadOptions(
                                        model_name_or_path=self.model_size_or_path,
                                        device=self.device,
                                        device_index=device_index,
                                        compute_type=self.compute_type,
                                        download_root=self.download_root,
                                        local_files_only=self.local_files_only,
                                    ))

    def loadWhisperModel(self):
        model = WhisperModel(
                                self.model_size_or_path,
                                device=self.device,
                                device_index=self.device_index,
                                compute_type=self.compute_type,
                                cpu_threads=self.cpu_threads,
                                num_workers=self.num_workers,
                                download_root=self.download_root,
                                local_files_only=self.local_files_only
                            )

        if self.use_v3_model:
            # 修正 V3 模型的 mel 滤波器组参数
            print("\n[Using V3 model, modify  number of mel-filters to 128]")
            extractor = model.feature_extractor
            # Keep the original dtype: CTranslate2 rejects the float64 that get_mel_filters returns.
            extractor.mel_filters = extractor.get_mel_filters(extractor.sampling_rate, extractor.n_fft, n_mels=128).astype(extractor.mel_filters.dtype)

        print(f"{'max_length: ':23}",model.max_length)
        print(f"{'num_samples_per_token: ':23}", model.num_samples_per_token)
        print("time_precision: ", model.time_precision)
        print("tokens_per_second: ", model.tokens_per_second)
        print("input_stride: ", model.input_stride)

        return model
