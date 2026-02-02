import torch
from torch.utils.data import Dataset , DataLoader

import cv2
import h5py
import numpy as np

import os
from tqdm import tqdm
from typing import Optional , Union


class VideoDataset(Dataset):

  def __init__(
    self,
    video_path : str,
    transformation = None,
    save_path : Optional[str] = None,
    train : bool = True,
    num_frames : int = 4, #total number of frames in context
    resize_to : tuple[int , int] = (64,64),
    fps : int = 30,
    sequence_stride : Optional[int] = None,
    fraction_of_dataset : float = 1.0,
    load_chunk_size : int = 1000, # chunk size when we are reading from hdf5,
    load_start_index : int = 0,
    preload_ratio : Optional[float] = None, # if not None -> then load only this ratio of cached frames
    preprocessed_read_step : int = 1, 
    preprocess_slice : Optional[tuple[Union[int , float] , Union[int , float]]] = None,

  ):
    self.video_path = video_path
    self.transformation = transformation
    self.save_path = save_path
    self.train = train
    self.num_frames = num_frames
    self.resize_to = resize_to
    self.fps = fps
    self.sequence_stride = sequence_stride
    self.load_chunk_size = load_chunk_size
    self.load_start_index = load_start_index
    self.preload_ratio = preload_ratio
    self.preprocessed_read_step = preprocessed_read_step
    self.preprocess_slice = preprocess_slice
    self.fraction_of_dataset = fraction_of_dataset

    self.frame_skip = max(1 , int(self.fps / self.sequence_stride))
    

    if save_path and os.path.exist(save_path):
      with h5py.File(save_path , 'r') as f:

        frames_dset = f['frames']
        total = len(frames_dset)
        n_frames = int(total if preload_ratio is None else max(0 , min(total , int(total * preload_ratio))))


        self.data = []
        for i in tqdm(range(load_start_index , n_frames , load_chunk_size) , desc=f"Loading {n_frames}"):
          chunk = frames_dset[i : min(i + load_chunk_size , n_frames)][:]
          self.data.extend(chunk)

        self.data = np.array(self.data)

    else:
      frames = self._preprocess_video()

      if self.save_path:
        with h5py.File(self.save_path , 'w') as f:
          f.create_dataset('frames' , data=frames , compression="lzf")

        with h5py.File(save_path , 'r') as f:
          frames = f['frames'][:]

    self.data = frames

  def _preprocess_video(self):

    print(f"Preprocessing vids : {self.video_path}")

    video = cv2.VideoCapture(self.video_path)
    total_frames = int(vide.get(cv2.CAP_PROP_FRAME_COUNT))

    frames = []

    step = max(1 , int(self.preprocessed_read_step))
    for i in tqdm(range(0 , total_frames , step) , desc="processing vid frames"):
      video.set(cv2.CAP_PROP_FRAME_COUNT , i)

      ret , frame = video.read()

      if not ret:
        break

      frame = cv2.cvtColor(frame , cv2.COLOR_BGR2RGB)
      frame = cv2.resize(frame , self.resize_to)
      frames.append(frame)

    video.release()

    frames = np.array(frames)

    if self.preprocess_slice is not None and len(frames) > 0:
      start , end = self.preprocess_slice

      n = len(frames)

      if isinstance(start , float) or isinstance(end,  float):
        s = 0 if start is None else int(n * max(0.0 , min(1.0 , float(start))))
        e = n if end is None else int(n * max(0.0 , min(1.0 , float(end))))
      else:
        s = 0 if start is None else int(start)
        e = n if end is None else int(end)
      
      s = max(0 , min(n , s))
      e = max(0 , min(n , e))

      frames = frames[s : e]

    return frames

  def __len__(self):

    max_valid_index = int((len(self.data) - (self.num_frames * self.frame_skip)) * self.fraction_of_dataset)
    return max_valid_index

  def __getitem__(self , index):

    if index >= len(self):
      raise IndexError("Index out of bounds")

    
    frame_seq = self.data[index : index + (self.num_frames * self.frame_skip) : self.frame_skip]

    if len(frame_seq) != self.num_frames:
      raise ValueError("Something went wrong")

    frame_seq = frame_seq.astype(np.float32) / 255.0

    if self.transformation is not None:
      transformed_frames = []

      for frame in frame_seq:
        trans_frame = self.transformation(frame)
        transformed_frames.append(trans_frame)

      frame_seq = torch.stack(transformed_frames , dim=0)

    else:
      frame_seq = torch.from_numpy(frame_seq).permute(0 , 3 , 1 , 2)

    return frame_seq , 0

  def __del__(self):
    if hasattr(self , 'h5_file'):
      self.h5_file.close()


    
    
    
    