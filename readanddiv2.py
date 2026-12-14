import os

def process_file(input_file, output_file):
    with open(input_file, 'r') as f:
        lines = f.readlines()
    
    # Keep every other line (remove 1 line every 2 lines)
    processed_lines = lines[::2]
    
    with open(output_file, 'w') as f:
        f.writelines(processed_lines)

def main():
    input_file = '/home/leoho/faceformer/data/train_list.txt'  # Replace with your input file name
    output_file = '/home/leoho/faceformer/data/train_list_div2.txt'  # Replace with your desired output file name

    if not os.path.exists(input_file):
        print(f"Error: Input file '{input_file}' not found.")
        return

    process_file(input_file, output_file)
    print(f"Processed file saved as '{output_file}'")

if __name__ == "__main__":
    main()
