def text_chunking(tokens: list, chunk_size: int, overlap: int) -> list:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        return []

    step = chunk_size - overlap
    out = []

    for i in range(0, len(tokens), step):
        output = tokens[i : i + chunk_size]
        out.append(output)

        if i + chunk_size >= len(tokens):
            break

    return out