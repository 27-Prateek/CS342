import cv2
import numpy as np


def load_and_crop_square(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    side = min(h, w)
    start_x = (w - side) // 2
    start_y = (h - side) // 2
    cropped = img[start_y:start_y + side, start_x:start_x + side]
    return cropped


def spatial_sampling(image_path, target_size):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    side = min(h, w)
    start_x = (w - side) // 2
    start_y = (h - side) // 2
    square = img[start_y:start_y + side, start_x:start_x + side]
    sampled = cv2.resize(square, (target_size, target_size), interpolation=cv2.INTER_NEAREST)
    return sampled


def quantize_intensity(image_path, bits):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    levels = 2 ** bits
    step = 256 // levels
    quantized = (img // step) * step
    return quantized


from scipy.io import savemat

def image_encoder(image_path, target_size, bits, output_file):
    sampled = spatial_sampling(image_path, target_size)

    levels = 2 ** bits
    step = 256 // levels
    quantized = (sampled // step) * step

    data = {
        "image": quantized,
        "resolution": target_size,
        "bit_depth": bits
    }

    savemat(output_file, data)

    return quantized


def encode_to_binary(image_path, target_size, bits, output_file):
    resolution_index = {100: 0, 200: 1, 400: 2, 800: 3}[target_size]
    bit_index = {1: 0, 2: 1, 4: 2, 8: 3}[bits]

    header = (resolution_index << 2) | bit_index

    sampled = spatial_sampling(image_path, target_size)

    levels = 2 ** bits
    step = 256 // levels
    quantized = (sampled // step) * step

    with open(output_file, "wb") as f:
        f.write(bytes([header << 4]))
        f.write(quantized.astype(np.uint8).tobytes())

    return quantized

def image_decoder(encoded_file):
    with open(encoded_file, "rb") as f:
        header_byte = f.read(1)[0]
        pixel_data = np.frombuffer(f.read(), dtype=np.uint8)

    header = header_byte >> 4
    resolution_index = (header >> 2) & 0b11
    bit_index = header & 0b11

    resolution_map = {0: 100, 1: 200, 2: 400, 3: 800}
    bit_map = {0: 1, 1: 2, 2: 4, 3: 8}

    size = resolution_map[resolution_index]
    bits = bit_map[bit_index]

    image = pixel_data.reshape((size, size))

    cv2.imshow("Decoded Image", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return image, size, bits


def main():
    image_path = input("Enter image path: ")

    cropped = load_and_crop_square(image_path)
    cv2.imshow("Cropped Square Image", cropped)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print("Select Spatial Resolution:")
    print("1. 100 x 100")
    print("2. 200 x 200")
    print("3. 400 x 400")
    print("4. 800 x 800")

    res_choice = int(input("Enter choice (1-4): "))
    resolution_map = {1: 100, 2: 200, 3: 400, 4: 800}
    target_size = resolution_map[res_choice]

    print("Select Intensity Resolution (Bit Depth):")
    print("1. 1 bit")
    print("2. 2 bits")
    print("3. 4 bits")
    print("4. 8 bits")

    bit_choice = int(input("Enter choice (1-4): "))
    bit_map = {1: 1, 2: 2, 3: 4, 4: 8}
    bits = bit_map[bit_choice]

    output_file = "encoded_image.bin"

    encode_to_binary(
        image_path=image_path,
        target_size=target_size,
        bits=bits,
        output_file=output_file
    )

    print("Image encoded and saved to", output_file)

    decoded_image, decoded_size, decoded_bits = image_decoder(output_file)

    print("Decoded Image Resolution:", decoded_size)
    print("Decoded Bit Depth:", decoded_bits)


if __name__ == "__main__":
    main()
