import os
import json

def create_index_json(main_folder, selected_folders, output_file="/fs/nexus-projects/genwildsplat/DL3DV-480p/DL3DV-10K-Appearance/test_index.json"):
    index_list = []

    for parent in selected_folders:
        parent_path = os.path.join(main_folder, parent)

        # Check if folder exists
        if os.path.isdir(parent_path):
            for child in sorted(os.listdir(parent_path)):
                child_path = os.path.join(parent_path, child)
                if os.path.isdir(child_path):
                    index_list.append(f"{parent}/{child}")
        else:
            print(f"⚠️ Skipping: {parent} (not found)")

    # Save to JSON
    with open(output_file, "w") as f:
        json.dump(index_list, f, indent=4)

    print(f"Index file created: {output_file}")


# Example usage
if __name__ == "__main__":
    main_folder = "/fs/nexus-projects/genwildsplat/DL3DV-480p/DL3DV-10K-Appearance"
    selected_folders = ["3K"]  # choose only these
    create_index_json(main_folder, selected_folders)