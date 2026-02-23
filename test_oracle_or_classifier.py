import argparse
from data_handler.dataset import MainDataset
from utils.main_utils import get_config_from_file
from models.feature_extractor_and_MLP import FeatureExtractor, MLP
import torch.nn.functional as F
import torch
from tqdm import tqdm

def main():
    #Config loading and param setting
    parser = argparse.ArgumentParser(description='Training and evaluation...')
    parser.add_argument('--config', '-c',
                         dest="filename",
                         metavar='FILE',
                         help='path to the config file',
                         default='')
    args = parser.parse_args()
    config= get_config_from_file(args)

    #Device setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("Device:::", device)

    #Data loading
    data = MainDataset(**config["data_params"])
    data.setup()
    test_loader = data.test_dataloader()

    train_for_lbl_index = config['exp_params']['train_for_lbl_index']
    n_classes = config['exp_params']['n_classes']

    model = config['exp_params']['model']
    img_hw = config['data_params']['img_hw']
    n_channels = config['data_params']['n_channels']
    latent_dim = config['exp_params']['latent_dim']

    if model == 'densenet121':
        feature_extractor = FeatureExtractor('densenet121').to(device)
    elif model == 'resnet_vgg':
        FeatureExtractor('resnet_vgg', weight_file="/home/rs9466/DL_Projects/PRJDML/models/resnet50_scratch_weight.pkl").to(device)
    elif model == "mlp-simple":
        feature_extractor = FeatureExtractor(model, latent_dim=latent_dim, img_hw = img_hw, data_channels=n_channels).to(device)
    elif model == "resnet_18":
        feature_extractor = FeatureExtractor(model).to(device)

    cls_model = MLP(feature_extractor.output_size, n_classes).to(device)

    cls_checkpoint = torch.load(config['ckpts']['classifier'], map_location=device)
    feature_extractor.load_state_dict(cls_checkpoint['oracle_fe'])
    cls_model.load_state_dict(cls_checkpoint['oracle_cls'])

    comb_stats = {}
    feature_extractor.eval()
    cls_model.eval()
    all_correct = 0
    all_counts = 0
    with torch.no_grad():
        for _, (real_img, real_lbls) in enumerate(tqdm(test_loader)):
            real_img = real_img.to(device)
            lbl0 = real_lbls[0].to(device)
            lbl1 = real_lbls[1].to(device)
            
            target_lbls = real_lbls[train_for_lbl_index]
            target_lbls = target_lbls.to(device)
            
            fe = feature_extractor(real_img)
            fe = fe.squeeze()
            logits = cls_model(fe)
            preds = torch.argmax(logits, dim=1)

            # loop through batch
            for i in range(len(target_lbls)):
                combo = (int(lbl0[i].item()), int(lbl1[i].item()))
                if combo not in comb_stats.keys():
                    comb_stats[combo]={'total': 0, 'correct': 0}
                comb_stats[combo]["total"] += 1
                all_counts+=1
                if preds[i].item() == target_lbls[i].item():
                    comb_stats[combo]["correct"] += 1
                    all_correct+=1
                
        # print accuracies per combination
        for combo, stats in comb_stats.items():
            if stats["total"] > 0:
                acc = stats["correct"] / stats["total"]
            else:
                acc = float("nan")
            print(f"Combo {combo}: {acc:.2%} accuracy ({stats['correct']}/{stats['total']})")
        
        print("Average Accuracy: " , all_correct/all_counts)

if __name__ == "__main__":
    main()