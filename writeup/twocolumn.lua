-- Helpers for building paper.md in twocolumn mode.
--
-- Figures: pandoc sizes `width="80%"` against \textwidth, the whole page.
-- Ordinary figures are sized against their column instead; a figure whose
-- image has the `.wide` class spans both columns as a figure*, sized against
-- the page.
--
-- Tables: pandoc writes every LaTeX table as a longtable, which refuses to run
-- in twocolumn mode. Each table becomes a plain, centered tabular instead (so
-- tables can no longer break across pages or columns). A table with a caption
-- (`: caption` under it) becomes a floating `table`.

if not FORMAT:match('latex') then
  return {}
end

local function latex(blocks)
  return (pandoc.write(pandoc.Pandoc(blocks), 'latex'):gsub('%s+$', ''))
end

function Figure(fig)
  -- `{.wide}` written on the image lands on the Image inside the Figure.
  local wide = fig.classes:includes('wide')
  fig:walk({ Image = function(img) wide = wide or img.classes:includes('wide') end })

  local env = wide and 'figure*' or 'figure'
  local open = '\\begin{' .. env .. '}\n\\centering'
  if not wide then
    -- Percent widths come out as fractions of \textwidth; inside this
    -- figure's group, make that the column width.
    open = open .. '\n\\setlength{\\textwidth}{\\linewidth}'
  end
  local label = fig.identifier ~= '' and ('\\label{' .. fig.identifier .. '}') or ''
  local close = '\\caption{' .. latex(fig.caption.long) .. '}' .. label
    .. '\n\\end{' .. env .. '}'

  -- Keep the images themselves as Image elements, so pandoc still finds,
  -- copies and converts them for the PDF build.
  local blocks = pandoc.Blocks({ pandoc.RawBlock('latex', open) })
  blocks:extend(fig.content)
  blocks:insert(pandoc.RawBlock('latex', close))
  return blocks
end

function Table(tbl)
  local caption_blocks = tbl.caption.long
  local has_caption = pandoc.utils.stringify(caption_blocks) ~= ''
  tbl.caption = { long = {}, short = nil }

  local out = latex({ tbl })

  -- longtable splits the table into head / foot / body parts. Keep the head,
  -- drop the foot (just \bottomrule), and put the bottom rule after the body.
  local head, body = out:match('^(.-)\\endhead%s*(.-)$')
  if not head then
    return nil
  end
  head = head:gsub('\\begin{longtable}%[%]', '\\begin{tabular}')
  body = body:gsub('^.-\\endlastfoot%s*', '')
  body = body:gsub('\\end{longtable}', '\\bottomrule\n\\end{tabular}')
  -- Shrink (never enlarge) a table that is wider than its column.
  -- (adjustbox can't do this here: it picks up the default graphics keys
  -- pandoc's template sets, and shrinks every table to nothing.)
  local tabular = '\\setbox0=\\hbox{%\n' .. head .. body .. '%\n}%\n'
    .. '\\ifdim\\wd0>\\linewidth\\resizebox{\\linewidth}{!}{\\box0}\\else\\box0\\fi'

  if not has_caption then
    return pandoc.RawBlock('latex', '\\begin{center}\n' .. tabular .. '\n\\end{center}')
  end

  local label = tbl.identifier ~= '' and ('\\label{' .. tbl.identifier .. '}') or ''
  return pandoc.RawBlock('latex',
    '\\begin{table}[htbp]\n\\centering\n\\caption{' .. latex(caption_blocks) .. '}'
    .. label .. '\n' .. tabular .. '\n\\end{table}')
end

-- Pandoc's template loads booktabs/array/calc only when the writer saw a
-- table; the tables are raw LaTeX now, so ask for them explicitly.
function Meta(meta)
  meta.tables = true
  return meta
end
