import yaml

def get_config_from_file(args):
     # Loading configuration parameters from the config file supplied when running the program
     with open(args.filename, 'r') as file:
          try:
               config = yaml.safe_load(file)
          except yaml.YAMLError as exc:
               print(exc)
     return config