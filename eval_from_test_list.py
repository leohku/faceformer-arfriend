import numpy as np
import librosa
import os,sys,shutil,argparse,copy,pickle
from faceformer import Faceformer
from transformers import Wav2Vec2FeatureExtractor,Wav2Vec2Processor

import torch
import ast

# template info
speaker_to_id = {
    "001Sky": 0,
    "002Shirley": 1,
    "003Alan": 2,
    "005Richard": 3,
    "006Vasilisa": 4,
    "007Jessica": 5,
    "008Kunio": 6
}
date_subjects = {
    "20231119": ["001Sky", "002Shirley"],
    "20231126": ["003Alan", "007Jessica"],
    "20231208": ["005Richard"],
    "20240126": ["008Kunio"],
    "20240128": ["001Sky", "007Jessica"]
}

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description='FaceFormer: Speech-Driven 3D Facial Animation with Transformers')
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--model_path", type=str, default="save_tf/270_model.pth", help='path to the .pth model')
    parser.add_argument("--dataset", type=str, default="data", help='base directory for dataset folder')
    parser.add_argument("--fps", type=float, default=30, help='frame rate')
    parser.add_argument("--period", type=int, default=30, help='period in PPE')
    parser.add_argument("--vertice_dim", type=int, default=55, help='number of vertices - unmasked: 24049*3, masked: 17543*3')
    parser.add_argument("--feature_dim", type=int, default=128, help='feature dimensions')
    parser.add_argument("--result_path", type=str, default="evals/arkit-test-set", help='path of the predictions')
    parser.add_argument("--train_subjects", type=str, default="001Sky 002Shirley 003Alan 005Richard 006Vasilisa 007Jessica 008Kunio")
    parser.add_argument("--eval_list", type=str, default="data/test_list.txt")
    args = parser.parse_args()
    
    # limit cpu usage
    os.environ['OMP_NUM_THREADS'] = '8'
    torch.set_num_threads(8)

    if not os.path.exists(args.result_path):
        os.makedirs(args.result_path)

    # build model
    model = Faceformer(args)
    model.load_state_dict(torch.load(args.model_path))
    model = model.to(torch.device(args.device))
    model.eval()
    
    # load eval list
    eval_targets = []
    with open(args.eval_list, 'r') as f:
         for line in f:
             eval_targets.append(line.strip())

    for eval in eval_targets:
        
        date_id = eval.split('_')[0]
        scenario_id = eval.split('_')[1]

        for actor in date_subjects[date_id]:
            print(f'Predicting {date_id+"_"+actor+"_"+scenario_id}...')
            # create one-hot vector
            one_hot_id = speaker_to_id[actor]
            one_hot = np.zeros(len(speaker_to_id))
            one_hot[one_hot_id] = 1
            one_hot = np.reshape(one_hot,(-1,one_hot.shape[0]))
            one_hot = torch.FloatTensor(one_hot).to(device=args.device)
            
            # load audio
            wav_path = os.path.join(args.dataset, 'wav', date_id+'_'+actor+'_'+scenario_id+'.wav')
            speech_array, sampling_rate = librosa.load(os.path.join(wav_path), sr=16000)
            processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
            audio_feature = np.squeeze(processor(speech_array,sampling_rate=16000).input_values)
            audio_feature = np.reshape(audio_feature,(-1,audio_feature.shape[0]))
            audio_feature = torch.FloatTensor(audio_feature).to(device=args.device)
            
            # make prediction
            prediction = model.predict(audio_feature, one_hot)
            prediction = prediction.squeeze() # (seq_len, V*3)
            prediction = prediction.detach().cpu().numpy()
            
            np.save(os.path.join(args.result_path, date_id+'_'+actor+'_'+scenario_id+'.npy'), prediction)
    
    print('All done!')

if __name__=="__main__":
    main()
