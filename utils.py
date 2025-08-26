import cv2
import numpy as np
import csv
from typing import List

def segment_characters(image: np.ndarray) -> List[np.ndarray]:
    # image is already binary, no need to convert to grayscale
    binary = image

    # Find contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Sort contours from left to right
    contours = sorted(contours, key=lambda ctr: cv2.boundingRect(ctr)[0])

    # Extract character images
    character_images = []
    for ctr in contours:
        x, y, w, h = cv2.boundingRect(ctr)
        if h > 20:  # Filter small contours
            char_img = image[y:y + h, x:x + w]
            character_images.append(char_img)

    return character_images

def read_results_from_csv(csv_path):
    results = {}
    with open(csv_path, 'r', newline='', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        for row in reader:
            try:
                frame_num = int(row.get('Frame Number', 0))
                car_id = int(float(row.get('Car ID', 0)))  # Convert float to int
                license_plate_text = row.get('License Plate Text', '')

                if frame_num not in results:
                    results[frame_num] = {}

                results[frame_num][car_id] = {
                    'license_plate_text': license_plate_text
                    # Add other fields as needed
                }
            except ValueError:
                # Handle invalid conversions gracefully
                print(f"Error converting Car ID to int for row: {row}")

    return results

def write_csv(results, output_path):
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Frame Number', 'Car ID', 'Car BBox', 'License Plate BBox', 'License Plate Text', 'BBox Score',
                         'Text Score'])

        for frame_nmr, cars in results.items():
            for car_id, data in cars.items():
                writer.writerow([
                    frame_nmr,
                    car_id,
                    data['car']['bbox'],
                    data['license_plate']['bbox'],
                    data['license_plate']['text'],
                    data['license_plate']['bbox_score'],
                    data['license_plate']['text_score']
                ])

def get_car(license_plate, vehicle_track_ids):
    x1, y1, x2, y2, score, class_id = license_plate

    foundIt = False
    for j in range(len(vehicle_track_ids)):
        xcar1, ycar1, xcar2, ycar2, car_id = vehicle_track_ids[j]

        if x1 > xcar1 and y1 > ycar1 and x2 < xcar2 and y2 < ycar2:
            car_indx = j
            foundIt = True
            break

    if foundIt:
        return vehicle_track_ids[car_indx]

    return -1, -1, -1, -1, -1
