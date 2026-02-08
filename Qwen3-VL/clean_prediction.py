import json
import re
from typing import List, Dict, Any

def parse_raw_text(raw_text: str, width: int, height: int) -> List[Dict[str, Any]]:
    """
    Parse various formats of raw_text and return standardized detections.
    Returns: [{"label": str, "bbox": [x1, y1, x2, y2]}, ...]
    """
    if not raw_text or not raw_text.strip():
        return []
    
    detections = []
    original_text = raw_text
    
    # Clean up common wrapper patterns
    raw_text = raw_text.strip()
    
    # Remove LaTeX math delimiters ($$...$$, \boxed{...})
    if raw_text.startswith('$$'):
        raw_text = re.sub(r'\$\$\s*', '', raw_text)
        raw_text = re.sub(r'\\boxed\{', '', raw_text)
        raw_text = re.sub(r'\}\s*\$\$', '', raw_text)
        raw_text = raw_text.replace('}', '')
    
    # Remove garbage characters at the start (e.g., "[{\"bbox샛")
    raw_text = re.sub(r'^\[\{[^\{]*?\n\n', '[{', raw_text)
    
    # Extract JSON from long explanatory text
    # Look for JSON array at the end of the text
    json_match = re.search(r'```json\s*(\[.*?\])\s*```', raw_text, re.DOTALL)
    if json_match:
        raw_text = json_match.group(1)
    else:
        # Try to find JSON array without code blocks
        json_match = re.search(r'(\[\s*\{.*?\}\s*\])\s*$', raw_text, re.DOTALL)
        if json_match:
            raw_text = json_match.group(1)
    
    # Handle narrative explanations that mention object and bbox
    # E.g., "the window is..." followed by "[0, 200, 998, 998]"
    if len(raw_text) > 200 and '[' in raw_text[-100:]:
        label = None
        
        # Pattern 1: "detect \"the label\"" or 'detect "the label"'
        quote_match = re.search(r'detect\s+["\']the\s+([^"\']+)["\']', raw_text.lower())
        if quote_match:
            label = quote_match.group(1).strip()
        
        # Pattern 2: "bounding box for the label is:" or "the label is:"
        if not label:
            for_match = re.search(r'(?:for|of)\s+the\s+(\w+(?:\s+\w+)?)\s+is:', raw_text.lower())
            if for_match:
                potential = for_match.group(1).strip()
                # Avoid extracting meta words
                if potential not in ['bounding box', 'image', 'task', 'rectangle']:
                    label = potential
        
        # Pattern 3: "of a/an/the single label" (from "fisheye view of a single window")
        if not label:
            of_match = re.search(r'of\s+(?:a|an|the)\s+(?:single\s+)?(\w+)', raw_text.lower())
            if of_match:
                potential = of_match.group(1).strip()
                # Avoid extracting things like "fisheye view", "image"
                if potential not in ['fisheye', 'view', 'image', 'picture', 'photo']:
                    label = potential
        
        # Pattern 4: "the label structure" or "the label glass"
        if not label:
            struct_match = re.search(r'the\s+(\w+)\s+(?:structure|glass|frame|is)', raw_text.lower())
            if struct_match:
                potential = struct_match.group(1).strip()
                if potential not in ['image', 'bounding', 'entire']:
                    label = potential
        
        # Extract bbox from the end
        bbox_match = re.search(r'`?\[(\d+,\s*\d+,\s*\d+,\s*\d+)\]`?\s*$', raw_text)
        
        if label and bbox_match:
            try:
                bbox_str = bbox_match.group(1)
                bbox = [float(x.strip()) for x in bbox_str.split(',')]
                if len(bbox) == 4:
                    detections.append({
                        "label": label.lower(),
                        "bbox": bbox
                    })
                    return detections
            except:
                pass
    
    # Handle XML format: <category>label</category><bbox>x1 y1 x2 y2</bbox>
    if '<category>' in raw_text and '<bbox>' in raw_text:
        category_pattern = r'<category>(.*?)</category>\s*<bbox>(.*?)</bbox>'
        matches = re.findall(category_pattern, raw_text)
        for label, bbox_str in matches:
            try:
                bbox_parts = bbox_str.strip().split()
                if len(bbox_parts) == 4:
                    bbox = [float(x) for x in bbox_parts]
                    detections.append({
                        "label": label.strip().lower(),
                        "bbox": bbox
                    })
            except:
                pass
        if detections:
            return detections
    
    # Try to parse as JSON
    try:
        # Handle wrapped results like {"result": "..."}
        if raw_text.strip().startswith('{"result":'):
            data = json.loads(raw_text)
            if "result" in data:
                raw_text = data["result"]
        
        # Parse JSON
        data = json.loads(raw_text)
        
        # Handle list of detections
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    # Format 1: {"label": "...", "bbox": [...]}
                    label = (item.get("label") or 
                            item.get("category") or 
                            item.get("class") or "").strip().lower()
                    
                    bbox = (item.get("bbox") or 
                           item.get("bbox_2d") or 
                           item.get("box") or [])
                    
                    # Handle bbox as string
                    if isinstance(bbox, str):
                        bbox_str = bbox.strip('[]')
                        bbox = [float(x.strip()) for x in bbox_str.split(',')]
                    
                    if label and isinstance(bbox, list) and len(bbox) == 4:
                        detections.append({
                            "label": label,
                            "bbox": [float(x) for x in bbox]
                        })
                    
                    # Format 2: {"ceiling light": "[x1, y1, x2, y2]"}
                    # Label is the key, bbox is string value
                    elif not label:
                        for key, value in item.items():
                            if isinstance(value, str) and '[' in value:
                                try:
                                    bbox_str = value.strip('[]"')
                                    bbox = [float(x.strip()) for x in bbox_str.split(',')]
                                    if len(bbox) == 4:
                                        detections.append({
                                            "label": key.strip().lower(),
                                            "bbox": bbox
                                        })
                                except:
                                    pass
                        
                elif isinstance(item, list):
                    # Format 3: [x1, y1, x2, y2, "label"]
                    if len(item) == 5 and isinstance(item[4], str):
                        try:
                            bbox = [float(item[0]), float(item[1]), 
                                   float(item[2]), float(item[3])]
                            label = item[4].strip().lower()
                            detections.append({
                                "label": label,
                                "bbox": bbox
                            })
                        except:
                            pass
                    # Format 4: [x1, y1, x2, y2] without label - skip these
                    # We can't use detections without labels
                    
        # Handle dict with nested structure
        elif isinstance(data, dict):
            # Skip if it's a "stages" format (long explanation)
            if "stages" in data:
                return []
            
            # Try to find detections in nested structure
            for key, value in data.items():
                if isinstance(value, list):
                    for item in value:
                        if isinstance(item, dict):
                            label = (item.get("label") or 
                                   item.get("category") or 
                                   key).strip().lower()
                            bbox = (item.get("bbox") or 
                                   item.get("bbox_2d") or [])
                            
                            if isinstance(bbox, str):
                                bbox_str = bbox.strip('[]"')
                                bbox = [float(x.strip()) for x in bbox_str.split(',')]
                                
                            if isinstance(bbox, list) and len(bbox) == 4:
                                detections.append({
                                    "label": label,
                                    "bbox": [float(x) for x in bbox]
                                })
                elif isinstance(value, str) and '[' in value:
                    # Format: {"label_name": "[x1, y1, x2, y2]"}
                    try:
                        bbox_str = value.strip('[]"')
                        bbox = [float(x.strip()) for x in bbox_str.split(',')]
                        if len(bbox) == 4:
                            detections.append({
                                "label": key.strip().lower(),
                                "bbox": bbox
                            })
                    except:
                        pass
    
    except (json.JSONDecodeError, ValueError, TypeError):
        # If JSON parsing fails, try regex patterns
        
        # Pattern 1: {"label": "...", "bbox": [...]}, or {"category": "...", "bbox": [...]}
        pattern1 = r'["\'](?:label|category)["\']\s*:\s*["\']([^"\']+)["\']\s*,\s*["\'](?:bbox|bbox_2d)["\']\s*:\s*\[([^\]]+)\]'
        matches = re.findall(pattern1, raw_text, re.IGNORECASE)
        for label, bbox_str in matches:
            try:
                bbox = [float(x.strip()) for x in bbox_str.split(',')]
                if len(bbox) == 4:
                    detections.append({
                        "label": label.strip().lower(),
                        "bbox": bbox
                    })
            except:
                pass
        
        if detections:
            return detections
        
        # Pattern 2: "label": [x1, y1, x2, y2] or "label": "[x1, y1, x2, y2]"
        pattern2 = r'["\']([^"\']+)["\']\s*:\s*["\[]([^\]"]+)[\]"]'
        matches = re.findall(pattern2, raw_text)
        for label, bbox_str in matches:
            if label.lower() in ['bbox', 'bbox_2d', 'box', 'result', 'stages']:
                continue
            try:
                bbox_str = bbox_str.strip('[]"')
                bbox = [float(x.strip()) for x in bbox_str.split(',')]
                if len(bbox) == 4:
                    detections.append({
                        "label": label.strip().lower(),
                        "bbox": bbox
                    })
            except:
                pass
    
    return detections


def clean_predictions(input_file: str, output_file: str, debug_file: str = None):
    """
    Clean raw predictions and convert to evaluation format.
    """
    print(f"Loading raw predictions from {input_file}...")
    with open(input_file, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
    
    raw_outputs = raw_data.get("raw_outputs", {})
    
    predictions = {}
    stats = {
        "total_images": 0,
        "images_with_detections": 0,
        "images_with_errors": 0,
        "total_detections": 0,
        "failed_to_parse": []
    }
    
    debug_info = {}
    
    print(f"Processing {len(raw_outputs)} images...")
    
    for filename, data in raw_outputs.items():
        stats["total_images"] += 1
        
        raw_text = data.get("raw_text", "")
        width = data.get("width", 640)
        height = data.get("height", 640)
        has_errors = "processing_errors" in data
        
        if has_errors:
            stats["images_with_errors"] += 1
        
        detections = parse_raw_text(raw_text, width, height)
        
        if detections:
            predictions[filename] = detections
            stats["images_with_detections"] += 1
            stats["total_detections"] += len(detections)
        else:
            predictions[filename] = []
            if raw_text.strip() and not has_errors:  # Had text but failed to parse
                stats["failed_to_parse"].append(filename)
                debug_info[filename] = {
                    "raw_text": raw_text[:500],
                    "errors": data.get("processing_errors", {})
                }
    
    # Save cleaned predictions
    output_data = {"predictions": predictions}
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    # Save debug info if requested
    if debug_file and debug_info:
        with open(debug_file, 'w', encoding='utf-8') as f:
            json.dump(debug_info, f, indent=2, ensure_ascii=False)
        print(f"✓ Saved debug info to {debug_file}")
    
    print(f"\n✓ Saved cleaned predictions to {output_file}")
    print(f"\nStatistics:")
    print(f"  Total images: {stats['total_images']}")
    print(f"  Images with detections: {stats['images_with_detections']}")
    print(f"  Images with processing errors: {stats['images_with_errors']}")
    print(f"  Total detections: {stats['total_detections']}")
    print(f"  Failed to parse: {len(stats['failed_to_parse'])}")
    print(f"  Success rate: {stats['images_with_detections']/stats['total_images']*100:.1f}%")
    
    if stats['failed_to_parse']:
        print(f"\nImages that failed to parse:")
        for filename in stats['failed_to_parse']:
            print(f"  - {filename}")
            # Show a snippet of what failed
            raw = raw_outputs[filename].get("raw_text", "")
            snippet = raw[:100].replace('\n', ' ')
            print(f"    Preview: {snippet}...")


if __name__ == "__main__":
    # Input and output file paths
    INPUT_FILE = "pred_qwen3vl_ollama_raw.json"
    OUTPUT_FILE = "pred_qwen3vl_ollama_cleaned.json"
    DEBUG_FILE = "failed_parses_debug.json"
    
    clean_predictions(INPUT_FILE, OUTPUT_FILE, DEBUG_FILE)
    
    print("\n" + "="*60)
    print("Cleaning complete! You can now run evaluation with:")
    print(f"  PRED_JSON = '{OUTPUT_FILE}'")
    print("="*60)