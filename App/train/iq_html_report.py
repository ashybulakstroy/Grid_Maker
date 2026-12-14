"""Offline beginner-friendly report; no extra dependencies."""
from html import escape
from datetime import datetime

ACTIONS = {
 'SET_BASELINE':'Установите исходную точку наблюдения',
 'COLLECT':'Продолжайте обычную обработку чеков',
 'CHECK_DATA':'Проверьте файлы обучающих данных',
 'CHECK_AND_TRAIN':'Проверьте данные и рассмотрите экспериментальное обучение',
 'KEEP_ACTIVE':'Оставьте действующую модель',
 'REVIEW_CANDIDATE':'Проверьте новую модель перед принятием',
}

def progress(data, previous, min_new, min_hard):
    new = None if previous is None else {k:v for k,v in data['samples'].items() if k not in previous}
    return {'new':None if new is None else len(new), 'hard':None if new is None else sum(v=='HARD' for v in new.values()), 'min_new':min_new,'min_hard':min_hard,'confirmed_cnn_errors':None}

def render(r):
    e=lambda x:escape(str(x))
    d=r['data']; p=r['progress']; c=d['counts']; code=r['decision']
    def bar(label,n,target):
        if n is None: return f'<p>{e(label)}: неизвестно — нет исходной точки.</p>'
        return f'<p><b>{e(label)}: {n} / {target}</b><br><progress value="{min(n,target)}" max="{target}"></progress><br>До порога: {max(0,target-n)}</p>'
    next_steps={
      'SET_BASELINE':'Если список предыдущего обучения неизвестен, сохраните копию текущего iq_report.json под именем iq_baseline.json в той же папке. Это начало наблюдения, а не история обучения.',
      'COLLECT':'Ничего не обучайте сейчас. Обрабатывайте чеки как обычно и повторите запуск контроллера после появления новых данных.',
      'CHECK_DATA':'Перед обучением устраните перечисленные ниже ошибки файлов и повторите запуск.',
      'CHECK_AND_TRAIN':'Проверьте разметку штатным collector.verified. Обучайте только экспериментальную модель. Сравните её с действующей на независимых фотографиях.',
      'KEEP_ACTIVE':'Не заменяйте рабочую модель. Изучите результаты сравнения.',
      'REVIEW_CANDIDATE':'Проверьте независимость теста и полный процесс построения сетки. Решение о замене принимайте вручную.'}
    comparison=r.get('comparison'); comp='<p>Не проводилось. Реальная точность CNN пока неизвестна.</p>'
    if comparison is not None:
        comp='<table>'+''.join(f'<tr><td>{e(label)}</td><td>{e(comparison[key])}</td></tr>' for label,key in [('Тестовых фотографий','n'),('Исправлено ошибок','improved'),('Новых ошибок','regressed'),('Старая CNN, медиана мс','active_ms'),('Новая CNN, медиана мс','candidate_ms')])+'</table><p>Измеряется только ONNX inference, не весь процесс обработки.</p>'
    rows=''.join(f'<tr><td>{e(label)}</td><td>{c.get(key,0)}</td><td>{e(desc)}</td></tr>' for key,label,desc in [('SILVER','SILVER','Кандидаты обычного качества, не ручная проверка'),('HARD','HARD','Сложный или альтернативный маршрут; не доказанная ошибка CNN'),('REJECTED','REJECTED','Отклонённые примеры'),('PENDING','PENDING','Нет результата отбора'),('EDITED','EDITED','Чеки с ручными правками, исключены'),('DUPLICATE_ACCEPTED','Повторные кандидаты','Не учитываются повторно')])
    errors=''.join(f'<li>{e(x)}</li>' for x in d['errors']) or '<li>Ошибок чтения не обнаружено.</li>'
    details=lambda obj: ''.join(f'<li>{e(k)}: {e(v)}</li>' for k,v in obj.items()) or '<li>Нет данных</li>'
    return f'''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>CNN IQ Controller V2</title><style>body{{font:16px/1.55 system-ui,sans-serif;background:#f4f6f8;color:#202a35;max-width:920px;margin:30px auto;padding:0 16px}}section{{background:white;padding:20px;margin:16px 0;border:1px solid #dce2e8;border-radius:10px}}h1,h2{{line-height:1.2}}h2{{font-size:20px}}progress{{width:100%;height:20px;accent-color:#24639b}}table{{border-collapse:collapse;width:100%}}td,th{{padding:9px;border-bottom:1px solid #ddd;text-align:left}}small{{color:#52606d}}code{{overflow-wrap:anywhere}}</style><h1>CNN IQ Controller V2</h1><small>Отчёт: {e(datetime.now().isoformat(timespec='seconds'))} · Не изменяет рабочую модель</small><section><h2>Что делать сейчас</h2><h3>{e(ACTIONS[code])}</h3><p>{e(r['reason'])}</p><p><b>Следующее действие:</b> {e(next_steps[code])}</p><small>Код решения: {e(code)}</small></section><section><h2>Готовность к обучению</h2>{bar('Новые уникальные кандидаты',p['new'],p['min_new'])}{bar('Новые HARD-кандидаты',p['hard'],p['min_hard'])}<p>Оба порога нужны для рекомендации обучения. Это предварительные правила, не прогноз улучшения качества.</p><small>Исходная точка: {e(r.get('baseline') or 'не установлена')}</small></section><section><h2>Накопленные данные</h2><p>Заданий: <b>{d['jobs']}</b> · Уникальных кандидатов: <b>{len(d['samples'])}</b></p><table><tr><th>Категория</th><th>Количество</th><th>Что означает</th></tr>{rows}</table><h3>Причины отклонения</h3><ul>{details(d['reasons'])}</ul><h3>Маршруты обработки кандидатов</h3><ul>{details(d['routes'])}</ul></section><section><h2>Качество CNN</h2><p>Подтверждённые ошибки CNN: <b>неизвестно</b>. Ошибки OCR, HARD и отклонения коллектора не доказывают ошибку CNN. Для оценки нужны независимые размеченные фотографии.</p>{comp}</section><section><h2>Диагностика файлов</h2><ul>{errors}</ul><p>Отчёт не запускает обучение и не меняет веса.</p><code>python -m App.train.iq_controller</code></section></html>'''
