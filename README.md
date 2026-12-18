# dptool

A vibecoded tool for extracting and converting assets from the
2011 video game **Deadly Premonition: The Director's Cut** (PC).

# Installing
```
pipx install .
```

# Usage

```
# List all files
dptool list DPSerial.001

# Extract all files
dptool extract DPSerial.001 out_dir

# Extract file specific files
dptool extract file1 file2 [...] DPSerial.001 out_dir

# Convert everything
dptool convert out_dir

# Convert a specific list of files
dptool convert file1 file2 [...] out_dir

# Specify model file format
dptool --output-format-model [gltf|blend] convert out_dir
```
