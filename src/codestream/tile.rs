use super::markers::*;

/// Resolves the effective quantization for a component, honoring T.800 A.6.4/A.6.5: a tile-part
/// QCC/QCD overrides the main header's, in the same precedence order as
/// [`effective_coding_style`]'s COC/COD resolution.
pub fn quant_for(cs: &Codestream, tile: u16, comp: usize) -> &Quantization {
    let mut tile_qcd: Option<&Qcd> = None;
    let mut tile_qcc: Option<&Qcc> = None;
    for &i in cs.tile_part_index(tile) {
        let tp = &cs.tile_parts[i as usize];
        if let Some(q) = tp.qcd() {
            tile_qcd = Some(q);
        }
        tile_qcc = tile_qcc.or_else(|| component_qcc(tp.qcc(), comp));
    }
    if let Some(qcc) = tile_qcc {
        return &qcc.quantization;
    }
    if let Some(q) = tile_qcd {
        return &q.quantization;
    }
    if let Some(qcc) = component_qcc(&cs.qcc, comp) {
        return &qcc.quantization;
    }
    &cs.qcd.quantization
}

/// The first QCC for `comp` in a header's list, which the parser ordered by component.
fn component_qcc(qcc: &[Qcc], comp: usize) -> Option<&Qcc> {
    let i = qcc.partition_point(|q| (q.component_index as usize) < comp);
    qcc.get(i).filter(|q| q.component_index as usize == comp)
}

/// The COD/COC found in `tile`'s tile-part headers, and whether any has a POC. T.800 A.6.1/A.6.2
/// only allow COD/COC in a tile's first tile-part, but nothing here depends on that.
pub fn tile_overrides(cs: &Codestream, tile: u16) -> (Option<&Cod>, Vec<&Coc>, bool) {
    let mut tile_cod = None;
    let mut tile_coc = Vec::new();
    let mut has_poc = false;
    for &i in cs.tile_part_index(tile) {
        let tp = &cs.tile_parts[i as usize];
        if let Some(c) = tp.cod() {
            tile_cod = Some(c);
        }
        tile_coc.extend(tp.coc().iter());
        if !tp.poc().is_empty() {
            has_poc = true;
        }
    }
    // By component, for `effective_coding_style`; a component's own stay in codestream order
    // (the sort is stable).
    if !tile_coc.is_sorted_by_key(|c| c.component_index) {
        tile_coc.sort_by_key(|c| c.component_index);
    }
    (tile_cod, tile_coc, has_poc)
}

/// Resolves T.800 A.6's precedence: a per-component COC beats a per-tile/main COD, and a
/// tile-part override beats the main header (tile COC > tile COD > main COC > main COD).
/// `tile_coc` is ordered by component, as `tile_overrides` returns it.
pub fn effective_coding_style<'a>(
    cs: &'a Codestream,
    tile_cod: Option<&'a Cod>,
    tile_coc: &[&'a Coc],
    comp: usize,
) -> &'a CodingStyle {
    let i = tile_coc.partition_point(|c| (c.component_index as usize) < comp);
    if let Some(c) = tile_coc.get(i)
        && c.component_index as usize == comp
    {
        return &c.coding_style;
    }
    if let Some(c) = tile_cod {
        return &c.coding_style;
    }
    let by = &cs.coc_by_comp;
    let i = by.partition_point(|&i| (cs.coc[i as usize].component_index as usize) < comp);
    if let Some(c) = by.get(i).map(|&i| &cs.coc[i as usize])
        && c.component_index as usize == comp
    {
        return &c.coding_style;
    }
    &cs.cod.coding_style
}

/// Resolves T.800 A.6.1's precedence for the MCT bit: a COD in the tile's first tile-part
/// overrides the main header's COD wholesale.
pub fn effective_mct(cs: &Codestream, tile_cod: Option<&Cod>) -> u8 {
    match tile_cod {
        Some(c) => c.multiple_component_transform,
        None => cs.cod.multiple_component_transform,
    }
}
